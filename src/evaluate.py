import numpy as np, logging, os, pickle as pk
import torch

from data_utils import ExpDataModule
from eval_utils import Evaluator, evaluate_predict_output
from modules import ExpModule, init_trainer

from options import args 

logging.basicConfig(format='%(asctime)s %(levelname)s: %(message)s', level=logging.INFO, datefmt='%m/%d %I:%M:%S %p')

def _get_hp(hparam):
    hp = {
        'lr': hparam.lr,
        'wd': hparam.wd,
        'txt_size': hparam.txt_size,
        'ts_size': hparam.ts_size,
        'num_attention_heads': hparam.num_attention_heads,
        'intermediate_multiplier': hparam.intermediate_multiplier,
        'dropout': hparam.dropout,
        'dropout_grud': hparam.dropout_grud,
        'queue_size': hparam.queue_size,
        'contrast_embed_dim': hparam.contrast_embed_dim,
        'temperature': hparam.temp,
        'alpha': hparam.alpha,
    }

    return hp 

def main():
    # 1. Initialize the model manually with your current args
    # This avoids the automated load_from_checkpoint constructor mismatch
    model = ExpModule(args) 
    
    # 2. Load only the weights from the checkpoint
    checkpoint = torch.load(args.load_ckpt, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'], strict=False)
    
    model.model.eval()
    
    # 3. Proceed with setup
    dm = ExpDataModule(args)
    dm.setup()

    # Focus only on the test set
    # You can toggle between normal test and missing-image test here
    test_loader = dm.test_dataloader_missing_image() 
    # print(test_loader)
    
    trainer = init_trainer(args)
    
    logging.info("Starting prediction on test set...")
    output = trainer.predict(model, dataloaders=test_loader)
    # for batch in output:
    #     print(batch)
    print(f'\n--- Results on TEST SET (Missing Image Case) ---')
    _ = evaluate_predict_output(output, args.task)

if __name__ == '__main__':
    main()
