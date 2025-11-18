import numpy as np
from scipy.optimize import fsolve,minimize,LinearConstraint
import matplotlib.pyplot as plt


def LinkageFunction(steps,params): #generates linkage path based on params
    #Set Parameters
    [r,c,s,p,q,u,v,phi]=params
    BGuess=[params[3]/2+params[5],(params[0]+params[2])/2+params[4]]
    h=0
    e=c/2


    #Initialize variables
    A=np.zeros(2)
    B=np.zeros(2)
    C=np.zeros(2)
    thetaS = np.empty((steps,1))
    linkPoints=np.empty((steps,2))  

    #Numerically generate points
    for x in range(0,round(steps)):
        theta = np.pi/2+np.pi*2*x/((steps-1))
        theta = theta%(2*np.pi)
        thetaS[x]=theta
        A[0]=u+r*np.cos(theta)
        A[1]=v+r*np.sin(theta)
        
        def Bfunc(B):
            return  [((p+u)-B[0])**2+((q+v)-B[1])**2-s**2,(A[0]-B[0])**2+(A[1]-B[1])**2-c**2]
        
        B = fsolve(Bfunc,BGuess)
        
        C[0]=A[0]+1/c*((B[0]-A[0])*e+(A[1]-B[1])*h)
        C[1]=A[1]+1/c*((B[1]-A[1])*e+(A[0]+B[0])*h)


        linkPoints[x,0]=C[0]
        linkPoints[x,1]=C[1]
        BGuess = B
    R=[[np.cos(phi), np.sin(phi)],[-np.sin(phi), np.cos(phi)]]
    linkPoints=np.dot(linkPoints,R)
    return linkPoints

def ellipFunction(n,x1,x2,a,b,h,k,yneg): 
    ellipPoints=np.empty((n,2))
    ellipPoints[:,0]=np.linspace(x1,x2,n)
    ellipPoints[:,1]=np.sqrt((1-((ellipPoints[:,0]-h)/a)**2))*b+k
    if yneg==False: #if y points are negative, to avoid having to use nonlinear solver update: made false so it is flipped
        ellipPoints[:,1]=-ellipPoints[:,1]
    ellipPoints[:,0]=ellipPoints[:,0]
    ellipPoints[:,1]=ellipPoints[:,1]
    return ellipPoints

if __name__ == "__main__":
    [r,c,s,p,q,u,v,phi]=[20,40,30,0,40,5,-10,-np.pi/6]
    params= [r,c,s,p,q,u,v,phi]
    linkPoints=LinkageFunction(1000,params)

    [x1,y1]=[5,30]
    [x2,y2]=[10,10]
    [h,k]=[0,0]
    data=np.concatenate((ellipFunction(365,0,-x2,x2,y1,h,k,True),ellipFunction(272,-x2,0,x2,y2,h,k,False),ellipFunction(100,0,x1,x1,y2,h,k,False),ellipFunction(263,x1,0,x1,y1,h,k,True)),axis=0) #number of points calculated based on size of ellipse, total steps is 1000

    plt.plot(linkPoints[:,0],linkPoints[:,1])
    plt.plot(data[:,0],data[:,1])
    scale=[-50,50]
    plt.xlim(scale)
    plt.ylim(scale)
    plt.show()