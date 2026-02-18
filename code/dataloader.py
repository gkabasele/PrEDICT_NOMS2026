import pandas as pd
import numpy as np
import os
import glob

import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import pickle
from tqdm import tqdm

import pdb

torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

"""
device_feature = ["element_dma_bk_vector", "agent_dma_bk_vector" , "element_id_vector"] 

alarm_features = ["parameter_dma_bk_vector", "parameter_value_description_vector", "severity_vector", "severity_level_vector"]
4, 4, 4, 32, 32, 32, 4, 4
"""
element_dma_bk_vector = range(0,32)
agent_dma_bk_vector = range(32,64)
element_id_vector = range(64,96)


parameter_dma_bk_vector=range(0,32)
parameter_value_description_vector=range(32,64)
severity_vector=range(64,68)
severity_level_vector=range(68,72)

IDX_NAME = [*element_dma_bk_vector, *agent_dma_bk_vector, *element_id_vector]
IDX_LIST = [*parameter_dma_bk_vector, *severity_vector, *severity_level_vector]
#print(IDX_LIST)
#exit()


class CIMDataset(Dataset):
    """
        This class is used to fecth the data from the disk in a "pytorch"
        compatible format
        
        Args:
            input_path (str): The path  of the directory where to get the data
            nstep (int): The number of 5min windows as input for the prediction
            npred (int): The number of 5min windows as output for the prediction
            train (bool): Variable stating if the dataset is used for training
            list_names (List[str]): The list of file to consider in input_path
    """
    def __init__(self, input_path, nstep=3, npred=3,train=False, list_names =None):
        super(CIMDataset,self).__init__()
        self.input_path = input_path
        if list_names is None:
            self.lst_names = list(range(len(glob.glob(f"{input_path}/*.csv"))))
        else:
            self.lst_names = list_names
        self.nstep = nstep
        self.npred = npred
        self.WINDOWS = nstep*5*60
        self.current_names=None
        self.current_key_names = None
        self.input_windowID = None
        self.train = train
        if self.train:
            if os.path.exists('cache__'):
                with open('cache__', 'rb') as inp:
                    self.idx = pickle.load(inp)
            else:
                self.idx = self.__retrieve_index()
                with open('cache__', 'wb') as inp:
                    pickle.dump(self.idx, inp)
                    
                    
  
    def __retrieve_index(self):
        n = len(self.lst_names) -self.npred -self.nstep
        lst = list()
        bar = tqdm(total=n)
        for i in range(n):
            _,_, target = self.__get_idx(self.lst_names[i])
            v = np.where(target[:,1]>0)[0]
            #print(target)
            #print(v)
            #exit()
            
            if len(v) >0:
                lst.append(self.lst_names[i])
            bar.update(1)
            bar.set_description(f"idx:{self.lst_names[i]} incident:{len(lst)}")
        bar.close()
        return lst
        
    def __len__(self):
        if self.train:
            return len(self.idx)
        else:
            return len(self.lst_names) -self.npred -self.nstep
        
    def __get_idx(self, idx):
        lst =list()
        for i in range(idx, idx+self.nstep):
            fname = f"timeFrame_{i}.csv"
            fname_in = os.path.join(self.input_path, fname)
            input_data = pd.read_csv(fname_in, parse_dates=[0,2,3,4]) #, date_format="%Y-%m-%d %H:%M:%S")
            lst.append(input_data)
            
        
            
        input_data = pd.concat(lst,ignore_index=True)
        
        input_data["alarm_start"] = pd.to_datetime(input_data["alarm_start"])
        input_data["alarm_chain_start"] = pd.to_datetime(input_data["alarm_chain_start"])
        input_data["alarm_chain_end"] = pd.to_datetime(input_data["alarm_chain_end"])
        input_data["windowID"] = pd.to_datetime(input_data["windowID"])

        #print(input_data["alarm_start"])
        #exit()
        self.input_windowID = input_data["windowID"].min()
        
        input_data["alarm_cpos"] = (input_data["alarm_start"]-input_data["alarm_chain_start"]).astype('timedelta64[s]')*1.0/(input_data["alarm_chain_end"]-input_data["alarm_chain_start"]) \
        .astype('timedelta64[s]')
        input_data["alarm_cpos"] = input_data["alarm_cpos"].fillna(1.0)
        
        input_data["alarm_wpos"] = (input_data["alarm_start"]-input_data["windowID"].min()).astype('timedelta64[s]')*1.0/self.WINDOWS
        input_data["alarm_wpos"] = input_data["alarm_wpos"].fillna(1.0)
        #print(input_data["windowID"].min())
        #print(input_data[["windowID", "alarm_chain_start", "alarm_start", "alarm_cpos", "alarm_wpos"]])
        
        input_data['element_dma_bk'] = input_data['element_dma_bk'].astype(str)
        input_data['agent_dma_bk'] = input_data['agent_dma_bk'].astype(str)
        input_data['element_id'] = input_data['element_id'].astype(str)

        
        names= ["element_dma_bk", "agent_dma_bk", "element_id"]
        features = [f"alarm_features_{idx}" for idx in IDX_LIST]
        nodename_vec = [f"device_features{idx}" for idx in IDX_NAME]
        others =["alarm_cpos", "alarm_wpos"]
        all_features = [*nodename_vec, *features, *others]
        
        keys = input_data[all_features]
        self.current_key_names = input_data[names]
        # get ground truth
        lst =list()
        for i in range(idx+self.nstep, idx+self.nstep+self.npred):
            fname = f"timeFrame_{i}.csv"
            fname_in = os.path.join(self.input_path, fname)
            out_data = pd.read_csv(fname_in, parse_dates=[0,2,3,4]) #, date_format="%Y-%m-%d %H:%M:%S")
            lst.append(out_data)
        out_data = pd.concat(lst,ignore_index=True)
        #print(out_data["issue_marked"])
        out_data.loc[out_data["issue_marked"]>0.0,"issue_marked"]=1.0
        #print(out_data["issue_marked"]==0.0)
        #exit()
        out_data['element_dma_bk'] = out_data['element_dma_bk'].astype(str)
        out_data['agent_dma_bk'] = out_data['agent_dma_bk'].astype(str)
        out_data['element_id'] = out_data['element_id'].astype(str)
        
        marked = ["issue_marked"]
        
        out_data = out_data[[*names,*marked]]
        out_data = out_data.groupby(names,as_index=False).max()
        #print(out_data)
        kdata = input_data[[*names, *nodename_vec, *others]].drop_duplicates()
        merged_data = kdata.merge(out_data, on=names, how='left', validate="m:m")
        merged_data.fillna(value={"issue_marked":-1.0},inplace=True)
        #print(merged_data)
        queries = merged_data[[*nodename_vec, *others]]
        name_queries = merged_data[names]
        labels = (merged_data["issue_marked"]==1.0).astype(int)

        #print(queries)
        #print(name_queries)
        #print(labels)
        #exit()
        
        target = np.zeros((len(labels), 2))
        idx = range(len(labels))
        target[idx, labels]=1
        #print(target)
        #print(labels.values)
        #exit()
        self.current_names = name_queries
        return keys.values, queries.values, target


    def __getitem__(self, idx):
        
        if self.train:
            idx = self.idx[idx]
        try:
            try:
                keys, queries, target = self.__get_idx(idx)
            except Exception as e:
                print(e)
                return torch.tensor([0]), torch.tensor([0]), torch.tensor([0])
        
            k = torch.tensor(keys, dtype=torch.float, device =  device)
            q = torch.tensor(queries, dtype=torch.float, device= device)
            y = torch.tensor(target, dtype=torch.float, device=device)
        
            return k,q,y
        except Exception as e:
            print(e)
        return torch.tensor([0]), torch.tensor([0]), torch.tensor([0])
    
    
    '''
        return the alarms, the devices, their class, the device name and the
        timestamp of the window. 
        @idx: the id of the first 5 min sub-window of the total window
    ''' 
    def getid(self, idx):
        k,q,y = self.__get_idx(idx) #self.__getitem__(idx)
        names = (self.current_names, self.current_key_names)
        wid = self.input_windowID
        return k,q,y, names, wid
        
if "__main__"==__name__:
    coreN_idx_11month =[(2, 8929), (8930, 9219), (9220, 9795), (9796, 10654), (10655, 11800), (11801, 13242), (13243, 14972), (14973, 16989), (16990, 19295), (19296, 21889), (21890, 24770)]
    path = "core_network_2024_with_topo_w5"
    nstep=6
    data = CIMDataset(path,nstep)
    count =0
    
    for i in range(0,len(data)):
        k, q, y = data[i]
        
        t = y[:,1].sum(), y[:,0].sum()
        if t[0]>1:
            print(i,t,y.shape)
            count+=1
    print(count)
    exit()
    test_dataloader = DataLoader(data, batch_size=1,num_workers=6)
    for i, X in enumerate(test_dataloader):
        k, q, y = X
        print(i, k.shape, q.shape, y.shape)
