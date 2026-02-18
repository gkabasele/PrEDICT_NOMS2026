import pandas as pd
import glob
import os
from tqdm import tqdm
import pdb
import pickle

# This script create a binary file of a Python dictionnary containing for each
# windows ID (timestamp), the index of the file containing the window ID

'''
    Args:
        -input_path: the path of the directory containing the 5-min windows
        -ouput_filename: the file where to write the mapping between the window ID
                         and the indexes.
'''
def create_mapping_idx_wid(input_path: str, output_filename:str)-> None:
    n_files = len(glob.glob(f"{input_path}/*.csv"))
    map_wid_index = dict()
   
    
    for i in tqdm(range(n_files)):
        fname = f"timeFrame_{i}.csv"
        fname_in = os.path.join(input_path, fname)
        input_data = pd.read_csv(fname_in, parse_dates=[0,2,3,4])
        map_wid_index[str(input_data["windowID"][0])] =  i
        
    with open(output_filename, 'wb') as fp:
        pickle.dump(map_wid_index, fp)

if __name__ == "__main__":
    
    dataset_path = "/home/hadoopuser/PrEDICT/notebooks/TEMPDATA/core_network_2024_with_topo_w5"
    filename = "/home/hadoopuser/PrEDICT/notebooks/lucia/wid_to_idx.pkl"
    create_mapping_idx_wid(dataset_path, filename)