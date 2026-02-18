import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import numpy as np
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import logging
import os

from torch.multiprocessing import Pool, Process, set_start_method
try:
     set_start_method('spawn')
except RuntimeError:
    pass

#os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:2048"

# Configure the logging
logging.basicConfig(filename='pmodel.log', level=logging.INFO)
logger = logging.getLogger(__name__)

torch.manual_seed(0)
np.random.seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DevPredict(torch.nn.Module):
    def __init__(self,key_dim, query_dim):
        super(DevPredict,self).__init__()
        self.key_dim = key_dim
        self.query_dim = query_dim
        
        self.attn = torch.nn.MultiheadAttention(embed_dim=query_dim, kdim=query_dim, vdim=key_dim+2, num_heads=3, batch_first=True,dropout=0.5)
        
        self.fuse = torch.nn.Sequential(torch.nn.Dropout(p=0.5),
                                        torch.nn.Linear(key_dim, query_dim),
                                        torch.nn.LayerNorm(query_dim, device=device),
                                        torch.nn.Linear(query_dim, query_dim), 
                                        )
        
        agg_em=query_dim + query_dim + 2
        edim = 32
        self.agg = torch.nn.Sequential(
                                      torch.nn.LayerNorm(agg_em, device=device),
                                      torch.nn.Dropout(p=0.5),
                                      torch.nn.Linear(agg_em, edim), 
                                      torch.nn.ReLU(),
                                      torch.nn.Linear(edim, edim), 
                                      torch.nn.ReLU(),
                                      torch.nn.Linear(edim,2),
                                      #torch.nn.Sigmoid(),
                                      torch.nn.Softmax(dim=-1),
                                      )
        
    def __forward__(self, k,q):
        query = q[:,:,0:-2]
        query = torch.permute(query,(1,0,2))
                
        key = k[:,:,0:-2]
        lst = list()
        for i in range(query.shape[0]):
            x = query[i].unsqueeze(0)
            v,_ = self.attn(x, key, k)
            lst.append(v)
        v = torch.cat(lst, dim=0)
        v = v.squeeze()
        v = torch.cat((q.squeeze(), v),dim=-1)
        y = self.agg(v)
        y = y.unsqueeze(0)
        return y
    
    def forward(self, k,q):
        query = q[:,:,0:-2]
        query = torch.permute(query,(1,0,2))
        
        
        key = k[:,:,0:-2]
        
        key = self.fuse(key)
        n = query.shape[0]
        key = key.expand(n,-1,-1)
        value = k.expand(n,-1,-1)
        #print(query.shape)
        #print(key.shape)
        #print(value.shape)
        #exit()
        v,w = self.attn(query, key, value)
        v = v.squeeze()
        v = torch.cat((q.squeeze(), v),dim=-1)
        y = self.agg(v)
        y = y.unsqueeze(0)
        
        #idx_x = torch.topk(w,1).indices
        #print(idx_x.shape)
        #idx_x = idx_x.squeeze()
        #print(idx_x)
        #print(k.shape)
        #print(q.shape)
        #print(w.shape)
        
        #exit()
        return y,w

def test_step(model, dataloader):
    from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix
    model.eval()
    tn = 0
    tp = 0
    pos = 0
    neg = 0
    lst_pred = list()
    lst_gt = list()
    for i, X in enumerate(dataloader):
        k, q, y = X
        #t = y[:,:,1].sum(), y[:,:,0].sum()
        try:
            with torch.no_grad():
                y_,_ = model(k,q)
        
        #idx_pos = torch.where(y[0,:,1]>0)[0]
        #idx_neg = torch.where(y[0,:,0]>0)[0]
            
            #y[0,:,1] selects the value of class 1 for each item in the batch.
            #y[0,:,0] selects the value of class 0 for each item in the batch.
            #This line compare the probability of class 1 to the probability of class 0 for each sample in the batch
            y_gt =  y[0,:,1] > y[0,:,0]
            y_pred = y_[0,:,1] > y_[0,:,0] #torch.where(y_[0,:,1]>0)[0]

        
        #print(y_gt)
        #print(balanced_accuracy_score(y_gt, y_pred))
        #print(accuracy_score(y_gt, y_pred))
        #print(f1_score(y_gt, y_pred))
            lst_pred.append(y_pred)
            lst_gt.append(y_gt)
        except:
            pass
    y_pred = torch.cat(lst_pred).cpu()
    y_gt = torch.cat(lst_gt).cpu()
    bacc = balanced_accuracy_score(y_gt, y_pred)
    acc = accuracy_score(y_gt, y_pred)
    f1 = f1_score(y_gt, y_pred)
    cm = confusion_matrix(y_gt, y_pred)
    tn = cm[0,0]
    fp = cm[0,1]
    fn = cm[1,0]
    tp = cm[1,1]
    tpr = tp/(tp+fn)
    fpr = fp/(fp+tn)
    logger.info(f"\nEvaluation:\n\tTPR:{tpr:0.3f}\n\tFPR:{fpr:0.3f}\n\tBACC:{bacc:0.3f}\n\tAcc:{acc:0.3f}\n\tF1-SCORE:{f1:0.3f}\n{cm}")
    return tpr, fpr

def test_step_testNEG(model, dataset, idx_skip):
    from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix
    model.eval()
    tn = 0
    tp = 0
    pos = 0
    neg = 0
    #lst_pred = list()
    #lst_gt = list()
    total_tn = 0
    total_fp = 0
    total_fn = 0
    total_tp =0
    n = len(dataset.lst_names)-dataset.npred -dataset.nstep
    bar = tqdm(total = n)
    for i in range(n):
        idx = dataset.lst_names[i]
        bar.update(1)
        if idx in idx_skip:
            continue
        try:    
            keys, queries, target, names, wid = dataset.getid(idx)
            
            k = torch.tensor(keys, dtype=torch.float, device =  device)
            q = torch.tensor(queries, dtype=torch.float, device= device)
            y = torch.tensor(target, dtype=torch.float, device=device) 
            k = k.unsqueeze(0)
            q = q.unsqueeze(0)
            y = y.unsqueeze(0)

            #t = y[:,:,1].sum(), y[:,:,0].sum()
            with torch.no_grad():
                y_,_ = model(k,q)
      
            y_gt =  y[0,:,1] > y[0,:,0]
            y_pred = y_[0,:,1] > y_[0,:,0] #torch.where(y_[0,:,1]>0)[0]
            tn, fp, fn, tp = confusion_matrix(y_gt.cpu(), y_pred.cpu(),labels=[0,1]).ravel()

            total_tn +=tn
            total_tp +=tp
            total_fn +=fn
            total_fp +=fp
            if total_tp+total_fn >0:
                tpr = total_tp/(total_tp+total_fn)*100
            else:
                tpr = 0
            if total_fp+total_tn > 0:
                fpr = total_fp/(total_fp+total_tn)*100
            else:
                fpr = 0
            bar.set_description(f"tpr:{tpr:.2f}% fpr:{fpr:.2f}%")
        except Exception as e:
            print(e)
            pass
   
    tpr = total_tp/(total_tp+total_fn)
    fpr = total_fp/(total_fp+total_tn)
    bar.close()
    logger.info(f"\nEvaluation:\n\tTPR:{tpr:0.3f}\n\tFPR:{fpr:0.3f}\n\t{total_tn}\t{total_fp}\n\t{total_fn}\t{total_tp}")
    return tpr, fpr

def get_link_by_w(W, names,tp):
    W = W.squeeze()
    topW = torch.topk(W,1)
    Widx = topW.indices
    Wvalue = topW.values
    #print(Widx.shape)
    #print(names[0])
    #print(names[1])
    d = {"devY_element_dma_bk":list(), "devY_agent_dma_bk":list(), "devY_element_id":list(), "devX_element_dma_bk":list(), "devX_W":list()}
    for k in range(Widx.shape[0]):
        if not tp[k]:
            continue
        incident_name = (names[0].iloc[k]["element_dma_bk"], names[0].iloc[k]["agent_dma_bk"], names[0].iloc[k]["element_id"])

        alarm_names = list()
        for k1 in range(Widx.shape[1]):
            d["devY_element_dma_bk"].append(names[0].iloc[k]["element_dma_bk"])
            d["devY_agent_dma_bk"].append(names[0].iloc[k]["agent_dma_bk"])
            d["devY_element_id"].append(names[0].iloc[k]["element_id"])
            d["devX_element_dma_bk"].append(names[1].iloc[Widx[k,k1].item()]["element_dma_bk"])
            d["devX_W"].append(Wvalue[k,k1].item())
            alarm_names.append((names[1].iloc[Widx[k,k1].item()]["element_dma_bk"],Wvalue[k,k1].item()))
        #print(f"{incident_name} <-- {alarm_names}")
    d = pd.DataFrame(d)
    d = d.groupby(["devY_element_dma_bk","devY_agent_dma_bk", "devY_element_id", "devX_element_dma_bk"], as_index=False).mean()
    return d

def get_name_predict(names, tp,d,dt):
    for i in range(names[0].shape[0]):
        name = names[0].iloc[i]["element_dma_bk"]
        v = dt.get(name,0)
        dt[name] = v+1
        v = d.get(name, 0)
        if tp[i]:
            v += 1
        d[name] = v
    return d, dt

def test_step_explain(model, dataset, idx_skip,outfile=""):
    from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix
    model.eval()
    tn = 0
    tp = 0
    pos = 0
    neg = 0
    
    total_tn = 0
    total_fp = 0
    total_fn = 0
    total_tp =0
    n = len(dataset.lst_names)-dataset.npred -dataset.nstep
    bar = tqdm(total = n)
    df = None
    fpname = [{},{},{},{}, {},{}]
    wid_lst = [list(), list(), list(), list(), list()]
    for i in range(n):
        idx = dataset.lst_names[i]
        bar.update(1)
        if idx in idx_skip:
            continue
        try:    
            keys, queries, target, names, wid = dataset.getid(idx)
            
            k = torch.tensor(keys, dtype=torch.float, device =  device)
            q = torch.tensor(queries, dtype=torch.float, device= device)
            y = torch.tensor(target, dtype=torch.float, device=device) 
            k = k.unsqueeze(0)
            q = q.unsqueeze(0)
            y = y.unsqueeze(0)

            #t = y[:,:,1].sum(), y[:,:,0].sum()
            #if t[0]<=0:
            #    continue
            with torch.no_grad():
                y_,W = model(k,q)
            
            y_gt =  y[0,:,1] > y[0,:,0]
            y_pred = y_[0,:,1] > y_[0,:,0] #torch.where(y_[0,:,1]>0)[0]
            
            tp = y_gt & y_pred
            tp = tp.cpu()
            if df is None:
                df = get_link_by_w(W,names,tp)
            else:
                df = pd.concat((df,get_link_by_w(W,names,tp)), ignore_index=True)
            
            #get false positive names
            y_neg = y[0,:,1] <= y[0,:,0]
            fp = y_neg & y_pred
            fp = fp.cpu()
            fpname[0], fpname[1] = get_name_predict(names, fp,fpname[0],fpname[1])
            fpname[2], fpname[3] = get_name_predict(names, tp, fpname[2], fpname[3])
            
            fpname[4], fpname[5] = get_name_predict(names, y_gt, fpname[4], fpname[5])
            
            tn, fp, fn, tp = confusion_matrix(y_gt.cpu(), y_pred.cpu(),labels=[0,1]).ravel()
            wid_lst[0].append(wid)
            wid_lst[1].append(tp)
            wid_lst[2].append(fp)
            wid_lst[3].append(tn)
            wid_lst[4].append(fn)
            total_tn +=tn
            total_tp +=tp
            total_fn +=fn
            total_fp +=fp
            if total_tp+total_fn >0:
                tpr = total_tp/(total_tp+total_fn)*100
            else:
                tpr = 0
            if total_fp+total_tn > 0:
                fpr = total_fp/(total_fp+total_tn)*100
            else:
                fpr = 0
            bar.set_description(f"tpr:{tpr:.2f}% fpr:{fpr:.2f}%")
        except Exception as e:
            print(e)
            pass
     
    tpr = total_tp/(total_tp+total_fn)
    fpr = total_fp/(total_fp+total_tn)
    bar.close()
    logger.info(f"\n{outfile}evaluation:\n\tTPR:{tpr:0.3f}\n\tFPR:{fpr:0.3f}\n\t{total_tn}\t{total_fp}\n\t{total_fn}\t{total_tp}")
    print(df)
    df.to_csv(f"{outfile}output.csv",sep=';')
    
    vnames, vf, vt, vp,vn = list(), list(), list(), list(), list()
    for k in fpname[0]:
        #fpname[0][k]=fpname[0][k]/fpname[1][k]
        vnames.append(k)
        vf.append(fpname[0][k])
        vp.append(fpname[1][k])
        vt.append(fpname[2][k])
        vn.append(fpname[4][k])
    df_fp = pd.DataFrame({"Device": vnames, "FP":vf, "TP":vt, "P":vn, "N":vp})
    #print(fpname[0].keys())
    #print(fpname[0].values())
    print(df_fp)
    df_fp.to_csv(f"{outfile}output_deviceW",sep=";")
    df_wid = pd.DataFrame({"WID":wid_lst[0], "TP":wid_lst[1], "FP":wid_lst[2], "TN":wid_lst[3], "FN": wid_lst[4]})
    df_wid.to_csv(f"{outfile}output_wid")
    print(df_wid)
    return tpr, fpr
    
def train_step(model, dataloader, criteria, optimizer):
    model.train()
    total_loss = 0
    total_nloss = 0
    total_ploss = 0
    ncount =0
    pcount=0
    count =0
    bar = tqdm()
    #skip = set()
    for i, X in enumerate(dataloader):
        
        bar.update(1)
        #if i in skip:
        #    continue
        optimizer.zero_grad()
        torch.cuda.empty_cache()
        try:
            k, q, y = X
            if (y.shape[1] <2): # or (y.shape[1] >3500):
                #skip.add(i)
                continue
            t = y[:,:,1].sum(), y[:,:,0].sum()
            if t[0]<=0:
                #bar.update(1)
                #skip.add(i)
                continue
        
            y_,_ = model(k,q)
        
            idx_pos = torch.where(y[0,:,1]>0)[0]
            idx_neg = torch.where(y[0,:,0]>0)[0]
        
            if idx_neg.shape[0]>0:
                gt_neg = y[:,idx_neg,:]
                y_neg = y_[:,idx_neg,:]
                loss0 = criteria(y_neg, gt_neg)
                total_nloss+=loss0.item()
                ncount+=1
            else:
                loss0 = torch.tensor(0)
        
            if idx_pos.shape[0]>0:
                gt_pos = y[:,idx_pos,:]
                y_pos = y_[:,idx_pos,:]
                loss1 = criteria(y_pos, gt_pos) 
                total_ploss+=loss1.item()
                pcount+=1
            else:
                loss1 = torch.tensor(0)

            loss = loss1 + loss0    
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            count +=1
            bar.set_description(f"posloss:{total_ploss/pcount:.2f} negloss:{total_nloss/ncount:.2f} avgloss:{total_loss/count:.2f}")
        except Exception as e:
            print(e)
            print(f"idx:{i}")
            #print(torch.cuda.memory_summary(device))
            #print(torch.cuda.memory_stats(device))
        torch.cuda.empty_cache()
    bar.close()
    return total_loss/count

def train_epoch(model, dataloader, criteria, optimizer,sepoch=0 , nepoch=100):
    writer = SummaryWriter('runs/modelv7')
    bestLoss = np.inf
    if sepoch>0:
        mpath = "modelv7_best.pth"
        checkpoint = torch.load(mpath)   
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        sepoch=checkpoint['epoch']
        bestLoss = checkpoint['loss']
        model.eval()
    
    for epoch in range(sepoch, sepoch+nepoch):
        loss = train_step(model, dataloader, criteria, optimizer)
        logger.info(f"\nepoch {epoch}: {loss:.4f}")
        writer.add_scalar('loss',loss, epoch)
        if bestLoss > loss:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'loss': loss,
                }, "modelv7_best.pth")
            bestLoss = loss
    torch.save({
                'epoch': sepoch+nepoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'loss': loss,
                }, "modelv7.pth")
    if epoch%100 == 0:
        tpr,fpr  =test_step(model, dataloader)
        writer.add_scalar('tpr',tpr, epoch//100)
        writer.add_scalar('fpr',fpr, epoch//100)
    writer.close()

def test_train():
    from dataloader import CIMDataset
    coreN_idx_11month =[(2, 8929), (8930, 9219), (9220, 9795), (9796, 10654), (10655, 11800), (11801, 13242), (13243, 14972), (14973, 16989), (16990, 19295), (19296, 21889), (21890, 24770)]
    
    list_names = list(range(coreN_idx_11month[0][0], coreN_idx_11month[10][1]))
    
    path = "core_network_2024_with_topo_w5"
    nstep = 6 # x*5 mns
    npred = 3 # x*5 mns
    dataset = CIMDataset(path, nstep, npred, True, list_names)
    #list_names2 = list(range(coreN_idx_11month[4][0], coreN_idx_11month[4][1]))
    #dataset2 = CIMDataset(path, nstep, npred,False, list_names2)
    
    print(len(dataset))
    #exit()
    ntrain = int(len(dataset)*0.8)
    ntest = len(dataset) - ntrain
    gn = torch.Generator().manual_seed(42)
    train_set, test_set = torch.utils.data.random_split(dataset, [ntrain, ntest], generator=gn)
    
    train_dataloader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=2)
    test_dataloader = DataLoader(test_set, batch_size=1, num_workers=2)
    #list_names = list(range(coreN_idx_11month[2][0], coreN_idx_11month[2][1]))
    #testset = CIMDataset(path, nstep, npred, False, list_names)

    #train_dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
    #test_dataloader = DataLoader(testset, batch_size=1)
    
    key_dim, query_dim = 136, 96
    model = DevPredict(key_dim, query_dim).to(device)
    print(model)
    criteria =  torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_epoch(model, train_dataloader, criteria, optimizer,1,150)
    mpath = "modelv7_best.pth"
    checkpoint = torch.load(mpath)
    model.load_state_dict(checkpoint['model_state_dict'])
    sepoch=checkpoint['epoch']
    bestLoss = checkpoint['loss']
    print(f"epoch {sepoch} loss {bestLoss}")
    model.eval()
    tpr,fpr  = test_step(model, train_dataloader)
    tpr,fpr  = test_step(model, test_dataloader)
    idx_skip = np.array(dataset.idx)[train_set.indices]
    
    #print(len(dataset))
    #print(idx_skip)
    #print(test_set.indices)
    #print(len(dataset.lst_names)-dataset.npred -dataset.nstep)
    #print(np.array(dataset.idx)[idx_skip])
    #print(len(dataset))
    #idx_skip = np.array(dataset.idx)[test_set.indices]
    tpr,fpr  = test_step_testNEG(model,dataset, idx_skip)
    #idx_skip = np.array(dataset.idx)[train_set.indices]
    test_step_explain(model,dataset, idx_skip)
    #test_step_explain(model,dataset2, [],"May_")

def test_on_trainedmodel():
    from dataloader import CIMDataset
    
    
    path = "core_network_2024_with_topo_w5"
    nstep = 3
    npred = 3
    dataset = CIMDataset(path, nstep, npred, True)
    
    
    ntrain = int(len(dataset)*0.8)
    ntest = len(dataset) - ntrain
    gn = torch.Generator().manual_seed(42)
    train_set, test_set = torch.utils.data.random_split(dataset, [ntrain, ntest], generator=gn)
    
    train_dataloader = DataLoader(train_set, batch_size=1, shuffle=True, num_workers=2)
    test_dataloader = DataLoader(test_set, batch_size=1, num_workers=2)
    
    
    #print(idx_skip)

    key_dim, query_dim = 136, 96
    model = DevPredict(key_dim, query_dim)

    mpath = "modelv7_best.pth"
    checkpoint = torch.load(mpath, weights_only=True)   
    model.load_state_dict(checkpoint['model_state_dict'])
    sepoch=checkpoint['epoch']
    bestLoss = checkpoint['loss']
    model.eval()
    print(sepoch, bestLoss)
    #test_step(model, train_dataloader)
    #test_step(model, test_dataloader)
    idx_skip = np.array(dataset.idx)[train_set.indices]
    #test_step_testNEG(model,dataset, idx_skip)
    #test_step_explain(model,dataset, idx_skip)
    idx_skip = np.array(dataset.idx)[test_set.indices]
    test_step_explain(model,dataset, [])
    
if __name__=="__main__":
    test_train()
    #test_on_trainedmodel()

