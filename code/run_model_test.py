import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from typing import Tuple,List, Union, Dict

import logging

import numpy as np
import pandas as pd

import pmodel
import dataloader

from pathlib import Path

import pdb
from datetime import datetime
import pickle

logger = logging.getLogger(__name__)
logging.basicConfig(filename="demo_test.log", encoding="utf-8", level=logging.INFO)

START_WINDOW = "2023-12-31 23:50:00"
END_WINDOW = "2024-11-11 00:25:00"


"""
    Run the model on the whole dataset and write the TPR and FPR to a file
    @Args:
        - dataset_path(str): The path of the directory with the dataset
        - model_path(str): The path to the ML model
        - res_file(str): File where to write the results
        - nstep(int): Size of the window (nstep*5mins) used for the prediction
        - npred(int): Size of the window (npred*5mins) to predict

"""
def test_model(dataset_path: str, model_path: str, res_file:str, nstep:int, npred:int) -> None:
    from dataloader import CIMDataset
    
    path = dataset_path
 
    dataset = CIMDataset(path, nstep, npred, True)
    
    print(f"Input Path: {dataset.input_path}")
    print(f"List name: {len(dataset.lst_names)}")
    print(f"Dataset Len: {len(dataset)}")
    
    ntrain = int(len(dataset)*0.8)
    ntest = len(dataset) - ntrain
    gn = torch.Generator().manual_seed(42)
    train_set, test_set = torch.utils.data.random_split(dataset, [ntrain, ntest], generator=gn)
    
    print(f"Size Train: {ntrain}")
    print(f"Size Test: {ntest}")
    
    train_dataloader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=2)
    test_dataloader = DataLoader(test_set, batch_size=1, num_workers=2)
    
    #print(idx_skip)

    key_dim, query_dim = 136, 96
    model = pmodel.DevPredict(key_dim, query_dim)

    mpath = model_path
    checkpoint = torch.load(mpath, weights_only=True, map_location=torch.device('cpu'))   
    model.load_state_dict(checkpoint['model_state_dict'])
    sepoch=checkpoint['epoch']
    bestLoss = checkpoint['loss']
    model.eval()
    print(sepoch, bestLoss)
    idx_skip = np.array(dataset.idx)[train_set.indices]
    idx_skip = np.array(dataset.idx)[test_set.indices]
    #tpr, fpr =  pmodel.test_step_explain(model,test_dataloader)
    tpr, fpr = pmodel.test_step_explain(model,dataset, [])
    
    with open(res_file, "w") as fres:
        fres.write(f"TPR: {tpr}, FPR: {fpr}\n")
        
        
"""
    Run the model on a subset of files chosen by indices.
    Return information on liable devices for each windows selected
    @Args:
        - dataset_path(str): The path of the directory with the dataset
        - model_path(str): The path to the ML model
        - indices(List[int]): The indices of the files to select in the directory
                              of the dataset
        - nstep(int): The size of the window for training (nstep*5mins)
        - npred(int): The size of the window to predict (npred*5mins)
    @return:
        - win_info (Dict[str,List[str]]): The list of liable devices 
                                          for each windows chosen by indices
        - win_num_device(Dict[str, int]): The number of device for each windows
                                          chosen by indices        
"""
def run_model_on_samples(dataset_path:str, 
                         model_path:str,
                         indices:List[int],
                         nstep:int=6, npred:int=6)->Tuple[Dict[str,List[str]],Dict[str,int]]:
    from dataloader import CIMDataset
    
    path = dataset_path
    #nstep = 6#len(indices)
    #npred = 6#len(indices)
    dataset = CIMDataset(dataset_path, nstep, npred, False)
    

    subset = torch.utils.data.Subset(dataset, indices)
    testloader_subset =  DataLoader(subset, batch_size=1, num_workers=2)
    
    
    #print(f"Number of file_names: {len(dataset.lst_names)}")
    #print(f"Dataset Len: {len(dataset)}")
    #print(f"Subset Len: {len(subset)}")
  
    key_dim, query_dim = 136, 96
    model = pmodel.DevPredict(key_dim, query_dim)

    mpath = model_path
    checkpoint = torch.load(mpath, weights_only=True, map_location=torch.device('cpu'))   
    model.load_state_dict(checkpoint['model_state_dict'])
    sepoch=checkpoint['epoch']
    bestLoss = checkpoint['loss']
    model.eval()
    print(f"sepoch: {sepoch}, bestLoss: {bestLoss}")
                      
    
    key,q,target,_,_ = dataset.getid(1)
    
    win_info = {}
    win_num_dev = {}
    
    for i, X in enumerate(testloader_subset):
        
        _, _, _, names, wid = dataset.getid(indices[0] + i*npred)

        names = names[0]["element_dma_bk"].values
        len(f"Number names: {names}")
        logger.info(f"Windows: {wid}")
        
        print(f"Predicting windows {wid}")

        k, q, y = X


        #print(f"Number of devices: {q.size()}")
        #print(f"Number of feature and device: {k.size()}")
        #print(f"Number of target: {y.size()}")
        
            
        try:
            with torch.no_grad():
                y_, _ = model(k,q)
                
            y_gt = y[0,:,1] > y[0,:,0]
            y_pred = y_[0,:,1] > y_[0,:,0]
                           
            
            correct_prediction, device_w_incident = get_device_with_incident(names, y_gt,y_pred)
            logger.info(f"Devices: {device_w_incident}")
            #print(f"Len devices with incident: {len(device_w_incident)}")
            #print(f"Len correct incident prediction: {len(correct_prediction)}")
            
            win_info[wid] = device_w_incident
            win_num_dev[wid] = q.size()[1]
        

    
        except Exception as e:
            print(e)
            pass
        
    return win_info, win_num_dev
    
"""
    Args:
        device_names (List(str)): names of the devices in the predicted windows
        ground_truth (List(bool)): Ground truth on the occurence of future incidents or not
        predictions (List(bool)): Predictions on the occurrences of an future incident
        
    Return:
        The list of device with correct predictions and the list of device for which
        the model predicted an incident.
        
"""
def get_device_with_incident(device_names: List[str], ground_truth: List[bool], predictions:List[bool])-> Tuple[List[str], List[str]]:
    correct_prediction = []
    device_w_incident = []
    for n, gt, pred in zip(device_names, ground_truth, predictions):
        if pred:
            device_w_incident.append(n)
        if pred and gt == pred:
            correct_prediction.append(n)
    return correct_prediction, device_w_incident
        
    
"""
    Args:
        start_date (str): The time of the first window to retrieve
        n_windows (int): The number of windows to predict
        window(int): The number of unit time window to make a full window
        end_date (str): The time of the last window to retrive
        win_size (int): The duration of a unit time window in minutes
        global_start_date (str): The date of the first window in the dataset
        global_end_window(str): The date the last window in the dataset
        
    Return:
        The time where the last window ends and the indices from where each
        windows starts.
"""
def get_indices_from_dates(wid_to_idx: dict, start_date:Union[str,datetime],
                           n_windows: int, window: int, win_size: int =5,
                           global_start_date: str=START_WINDOW, 
                           global_end_date: str=END_WINDOW)-> Tuple[str, list]:
    
    fmt = '%Y-%m-%d %H:%M:%S'
    if type(start_date) == str:
        start_datetime = datetime.strptime(start_date, fmt)
        wid_check = start_date
    else:
        start_datetime = start_date
        wid_check = datetime.strftime(start_date, fmt)
    
    if wid_check not in wid_to_idx :
        raise ValueError(f"There is no alarms starting at the time {start_date}")
    
   
    global_start_datetime = datetime.strptime(global_start_date, fmt)
    global_end_datetime = datetime.strptime(global_end_date, fmt)
    
    if start_datetime < global_start_datetime:
        raise ValueError(f"The date of the first window can not be before {global_start_date}")
    if start_datetime > global_end_datetime:
        raise ValueError(f"The date of the first window can not be after {global_end_date}")
        
    start_sec = start_datetime.timestamp()
    
    windows_list = []
    
    current_number_win = 0
    i = 0
    
    # Some time period are missing (e.g alarms for the beginning of a month only exist) 
    # So given a valid start date we need to get the index of the n_windows next
    # valid windows
    while current_number_win < n_windows:
        tmp_date_sec = start_sec + (i*window*win_size*60)
        candidate_wid = datetime.fromtimestamp(tmp_date_sec).strftime(fmt)
        if candidate_wid in wid_to_idx:
            windows_list.append(candidate_wid)
            current_number_win += 1
        i += 1
    
        
    indices = [wid_to_idx[wid] for wid in windows_list]
    print(f"Indices: {indices}")
    
    return windows_list, indices
    
if __name__ == "__main__":
    
    nstep = 6
    npred = 6
    
    dataset_path = Path( "/home/hadoopuser/PrEDICT/notebooks/TEMPDATA/core_network_2024_with_topo_w5")
    model_path = Path("/home/hadoopuser/PrEDICT/notebooks/lucia/modelv7_best_jupyter.pth")

    map_filename = Path("/home/hadoopuser/PrEDICT/notebooks/lucia/wid_to_idx.pkl")
    res_filename = Path(f"/home/hadoopuser/PrEDICT/notebooks/lucia/results_{nstep}_{npred}.txt")
    
    
    
    if not dataset_path.exists():
        raise ValueError(f"Missing file: {dataset_path}")
        
    if not model_path.exists():
        raise ValueError(f"Missing file: {model_path}")
        
    if  not map_filename.exists():
        raise ValueError(f"Missing file:{map_filename}")
        
    
    with open(map_filename, "rb") as fp:
        test_model(str(dataset_path), str(model_path), str(res_filename), nstep, npred)
        #n_windows = 4
        #n_step = 6
        #start_date = "2023-12-31 23:50:00" # first index 11966
            
            
        #map_wid_to_idx = pickle.load(fp)
        
        #windows, indices = get_indices_from_dates(map_wid_to_idx, start_date, n_windows, n_step)
        #print(f"WindowsID: {windows}")
        #print(f"Indices: {indices}")
        #run_model_on_samples(str(dataset_path), str(model_path),indices)
    
