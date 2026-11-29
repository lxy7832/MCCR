def main():
 """Build fresh STHGCN graphs with original graph builder and frozen e36 parameters."""
 import pathlib,sys,json,types,hashlib,torch,os
 PACKAGE=pathlib.Path(__file__).resolve().parents[1]
 ROOT=pathlib.Path(os.environ.get('MCCR_RUN_ROOT',str(PACKAGE))).resolve();sys.path.insert(0,str(PACKAGE/'code/src'));sys.path.insert(0,str(PACKAGE/'code/src/sthgcn_runtime/utils'))
 from poi_core.sthgcn_graph_prepare import generate_hypergraph_from_file
 sample=ROOT/'runs/preprocessed/sample.csv';out=ROOT/'runs/preprocessed';cfg=json.loads((ROOT/'configs/protocol_inputs/protocol/prepare_sthgcn_graph_palembang.json').read_text(encoding='utf8'))
 args=types.SimpleNamespace(**cfg['graph_args']);torch.set_num_threads(4)
 g1,g2=generate_hypergraph_from_file(str(sample),str(out),args)
 torch.save(g1,out/'ci2traj_pyg_data.pt');torch.save(g2,out/'traj2traj_pyg_data.pt')
 report={'city':'palembang','graph_args':cfg['graph_args'],'sample_sha256':hashlib.sha256(sample.read_bytes()).hexdigest(),'graphs':{n:{'sha256':hashlib.sha256((out/f).read_bytes()).hexdigest(),'nodes':int(x.x.shape[0]),'edges':int(x.edge_index.shape[1])} for n,f,x in [('ci2traj','ci2traj_pyg_data.pt',g1),('traj2traj','traj2traj_pyg_data.pt',g2)]}}
 (out/'GRAPH_BUILD.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(json.dumps(report),flush=True)

if __name__ == '__main__':
 main()
