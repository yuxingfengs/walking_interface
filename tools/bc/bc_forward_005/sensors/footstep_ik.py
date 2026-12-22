"""NAO R2022b leg geometry; coupled 11-DoF numerical double-foot IK.

Torso frame x forward, y left, z up. Sole reference is FSR box bottom center;
orientation is foot-frame orientation (not the FSR's rotated X/Y axes).
"""
import numpy as np


def rotation(axis, angle):
    axis=np.asarray(axis,dtype=float);axis=axis/np.linalg.norm(axis)
    x,y,z=axis;k=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+np.sin(angle)*k+(1-np.cos(angle))*(k@k)


def forward(q):
    poses=[]
    for side in range(2):
        sign=1 if side==0 else -1
        p=np.array([0.,sign*.05,-.085]);r=np.eye(3)
        axes=((0,1,-sign),(1,0,0),(0,1,0),(0,1,0),(0,1,0),(1,0,0))
        offsets=((0,0,0),(0,0,0),(0,0,0),(0,0,-.1),(0,0,-.1029),(0,0,0))
        for j,(axis,offset) in enumerate(zip(axes,offsets)):
            p=p+r@offset;r=r@rotation(axis,q[6*side+j])
        p=p+r@np.array([.02,sign*.007,-.046])
        t=np.eye(4);t[:3,:3]=r;t[:3,3]=p;poses.append(t)
    return np.asarray(poses)


