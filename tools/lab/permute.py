"""permute.py IN OUT HABITS: the same v5 network with its neurons in another order: often active ones together."""
import numpy as np,sys
d=np.fromfile(sys.argv[1],dtype=np.uint8); R,H,P=150210,1024,512
assert bytes(d[:8])==b'SDNNUE20' and int.from_bytes(d[8:12],'little')==H and int.from_bytes(d[12:16],'little')==R and d[16]==32
order=np.argsort(-np.loadtxt(sys.argv[3]),kind='stable'); both=np.concatenate([order,order+P])
o=d.copy(); a=20; o[a:a+2*H]=d[a:a+2*H].reshape(H,2)[both].ravel(); a+=2*H
w=d[a:a+R*H].reshape(R,H); o[a:a+R*H]=w[:,both].ravel(); a+=R*H
w=d[a:a+32*H*32].reshape(32,2,H,16); o[a:a+32*H*32]=w[:,:,both].ravel(); o.tofile(sys.argv[2]); print('written',o.size)
