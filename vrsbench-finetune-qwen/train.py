import argparse
import json
from pathlib import Path

from torch.utils.data import Dataset, DataLoader
from PIL import Image

from transformers import (
    AutoProcessor,
    AutoModelForVision2Seq,
    AdamW,
    get_linear_schedule_with_warmup,
)

from accelerate import Accelerator


class JsonlImageTextDataset(Dataset):
    def __init__(self, jsonl_path):
        self.samples = []
        jsonl_path = Path(jsonl_path)
        base_dir = jsonl_path.parent
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                image_path = data.get('image')
                caption = data.get('text')
                if not image_path or not caption:
                    continue
                image_path = Path(image_path)
                if not image_path.is_absolute():
                    image_path = (base_dir / image_path).resolve()
                if not image_path.exists():
                    continue
                self.samples.append({'image': str(image_path), 'text': caption.strip()})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img = Image.open(item['image']).convert('RGB')
        return {
            'image': img,
            'text': item['text'],
        }


class CaptionCollator:
    def __init__(self, processor, max_length, prompt_text=None):
        self.processor = processor
        self.max_length = max_length
        self.prompt_text = prompt_text.strip() if prompt_text else None

    def __call__(self, batch):
        images = [b['image'] for b in batch]
        captions = [b['text'] for b in batch]

        if self.prompt_text:
            text_inputs = [self.prompt_text] * len(batch)
        else:
            text_inputs = captions

        model_inputs = self.processor(
            images=images,
            text=text_inputs,
            padding='longest',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )

        tokenizer = getattr(self.processor, 'tokenizer', None)
        if tokenizer and tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        pad_token_id = tokenizer.pad_token_id if tokenizer else None
        if tokenizer is None:
            raise ValueError('Processor must expose a tokenizer to prepare caption labels.')

        if self.prompt_text:
            label_tokens = tokenizer(
                captions,
                padding='longest',
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt',
            )
            labels = label_tokens['input_ids']
        else:
            labels = model_inputs['input_ids'].clone() if 'input_ids' in model_inputs else None

        if labels is not None and pad_token_id is not None:
            labels[labels == pad_token_id] = -100
        if labels is None:
            raise ValueError('Unable to build labels for the batch. Check processor outputs.')

        model_inputs['labels'] = labels
        return model_inputs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', type=str, required=True)
    parser.add_argument('--train_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--per_device_train_batch_size', type=int, default=8)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--processor_name_or_path', type=str, default=None)
    parser.add_argument('--prompt_text', type=str, default='Caption this image.', help='Generic instruction prompt fed to the model before decoding. Leave empty to train without a prompt.')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--num_workers', type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = Accelerator(fp16=args.fp16)

    processor_name = args.processor_name_or_path or args.model_name_or_path
    processor = AutoProcessor.from_pretrained(processor_name)

    if hasattr(processor, 'tokenizer') and processor.tokenizer.pad_token is None and processor.tokenizer.eos_token is not None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    train_dataset = JsonlImageTextDataset(args.train_file)
    prompt_text = args.prompt_text.strip() if args.prompt_text else None
    collate_fn = CaptionCollator(processor, args.max_length, prompt_text=prompt_text)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = AutoModelForVision2Seq.from_pretrained(args.model_name_or_path)

    model.train()

    optimizer = AdamW(model.parameters(), lr=args.lr)

    total_steps = (len(train_dataloader) // args.gradient_accumulation_steps) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    model, optimizer, train_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, scheduler
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for epoch in range(args.epochs):
        for step, batch in enumerate(train_dataloader):
            batch = {k: v.to(accelerator.device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            loss = loss / args.gradient_accumulation_steps
            accelerator.backward(loss)

            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            if global_step % 50 == 0:
                accelerator.print(f"Epoch {epoch+1} Step {global_step} Loss {loss.item():.4f}")

        # Save checkpoint at epoch end
        unwrapped = accelerator.unwrap_model(model)
        accelerator.save(unwrapped.state_dict(), str(output_dir / f'model_epoch_{epoch+1}.pt'))

    # Final save
    unwrapped = accelerator.unwrap_model(model)
    accelerator.save(unwrapped.state_dict(), str(output_dir / 'model_final.pt'))


if __name__ == '__main__':
    main()
