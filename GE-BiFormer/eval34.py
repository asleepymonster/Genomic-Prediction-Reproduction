from continued_trainer import *
from dataset import preprocess_snp_matrix
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
import random
os.chdir(Path(__file__).parent)
torch.set_num_threads(6)
seed=config['random_state']
random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
import os
root = Path(os.environ.get('G2F_DATA', Path(__file__).resolve().parent / 'data'))
def read(n,**kw):return pd.read_csv(next(root.glob(str(n)+'_*')),**kw)
g=read(5,sep='\t',skiprows=1,index_col=0)
e=read(6,index_col=0)
x=read(1,usecols=['Hybrid','Env','Yield_Mg_ha']).drop_duplicates(['Hybrid','Env']).dropna()
print(g.shape,e.shape,x.shape,g.index.is_unique,e.index.is_unique)
assert g.index.is_unique and e.index.is_unique
x=x[x.Hybrid.isin(g.index)&x.Env.isin(e.index)]
a,c=train_test_split(x,test_size=.2,random_state=seed)
a,b=train_test_split(a,test_size=.2,random_state=seed)
parts=dict(train=a,val=b,test=c)
print(len(x),x.Hybrid.nunique(),x.Env.nunique())
for k,v in [('test',c)]:print(k,len(v), 'unseen hybrid/env rows', (~v.Hybrid.isin(a.Hybrid)).sum(),(~v.Env.isin(a.Env)).sum())
pd.testing.assert_frame_equal(pd.concat(parts,names=['split','row']).reset_index(),pd.read_csv('split.csv'))
g=pd.DataFrame(preprocess_snp_matrix(g.fillna(.5).values.astype('float32')),index=g.index)
e=e.fillna(e.loc[a.Env.unique()].mean())
def scale(df,ids,sc):
    z=sc.fit(df.loc[ids.unique()]).transform(df).astype('float32')
    assert np.isfinite(z).all()
    return dict(zip(df.index,z))
G=scale(g,a.Hybrid,RobustScaler()); E=scale(e,a.Env,StandardScaler())
def loader(v,shuffle=False):
    data=[dict(snp=G[h],env=E[t],trait=y,hybrid_id=h,env_id=t) for h,t,y in v[['Hybrid','Env','Yield_Mg_ha']].values]
    return DataLoader(GeneEnvDataset(data),batch_size=config['batch_size'],shuffle=shuffle)
m=GeneEnvAttentionModelWithMoE(g.shape[1],e.shape[1],num_traits=1)
device='cuda' if torch.cuda.is_available() else 'cpu'
print(device,sum(p.numel() for p in m.parameters()))
m.to(device)
m.load_state_dict(torch.load('epoch34.pt',map_location=device,weights_only=True));m.eval()
rows=[]
with torch.no_grad():
    for k,v in [('test',c)]:
        p=torch.cat([m(d['snp'].to(device),d['env'].to(device),hard_clustering=True)[0].reshape(-1).cpu() for d in loader(v)])
        y=torch.tensor(v.Yield_Mg_ha.values,dtype=torch.float32)
        v.assign(prediction=p.numpy()).to_csv('epoch34_test_predictions.csv',index=False)
        rows.append(dict(split=k,epoch=34,loss=nn.HuberLoss()(p,y).item(),pcc=np.corrcoef(y,p)[0,1],r2=r2_score(y,p)))
print(rows);pd.DataFrame(rows).to_csv('epoch34_metrics.csv',index=False)

