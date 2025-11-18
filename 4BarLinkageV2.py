import numpy as np
from scipy.optimize import fsolve,minimize,LinearConstraint
import matplotlib.pyplot as plt



def LinkageFunction(steps,params): #generates linkage path based on params
    #Set Parameters
    [r,c,s,p,q,u,v,e,phi]=params
    BGuess=[params[3]/2+params[5],(params[0]+params[2])/2+params[4]]
    h=0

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
        A[1] = v+r*np.sin(theta)
        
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

def huber_loss(y_true, y_pred, delta=1.0): 
    residual = np.abs(y_true - y_pred)
    huber_loss = np.where(residual < delta, 0.5 * residual**2, delta * (residual - 0.5 * delta))
    return np.sum(huber_loss)

def tukey_loss(y_true, y_pred, c=4.685):
    residual = np.abs(y_true - y_pred)
    tukey_loss = np.where(residual <= c, 0.5 * residual**2, 0.5 * c**2 + c * (residual - c / 2))
    return np.sum(tukey_loss)

def L2_loss(y_true,y_pred):
    L2_loss=(y_true-y_pred)**2
    return np.sum(L2_loss)

def loss_function(params,data):
    steps=len(data)
    generated_points=LinkageFunction(steps,params)
    return L2_loss(data, generated_points)

if __name__ == "__main__":
    
    #Generate Wing Trace (experimental data)
    data=np.concatenate((ellipFunction(263,0,-1.74,1.74,9.96,0,0,True),ellipFunction(100,-1.74,0,1.74,3.42,0,0,False),ellipFunction(272,0,9.85,9.85,3.42,0,0,False),ellipFunction(365,9.85,0,9.85,9.96,0,0,True),),axis=0) #number of points calculated based on size of ellipse, total steps is 1000

    #params=[r,c,s,p,q,u,v,e]
    #[r,c,s,p,q,u,v,e]=[10,30,20,30,0,-5,-5,5,0]
    [r,c,s,p,q,u,v,e,phi]=[7,45,13,40,0,-5,-5,5,-np.pi/6]
    e=c/2
    params=[r,c,s,p,q,u,v,e,phi]
    
    #plt.plot(data[:,0],data[:,1])
    '''linkPoints=LinkageFunction(1000,params)
    plt.plot(linkPoints[:,0],linkPoints[:,1])
    plt.plot(data[:,0],data[:,1])
    plt.show()
    exit()'''

    #rotate clockwise
    '''phi=-np.pi/8
    R=[[np.cos(phi), np.sin(phi)],[-np.sin(phi), np.cos(phi)]]
    print(R)
    linkPoints=LinkageFunction(1000,params)
    plt.plot(data[:,0],data[:,1])
    linkPoints=np.dot(linkPoints,R)
    plt.plot(linkPoints[:,0],linkPoints[:,1])
    plt.show()
    exit()'''

    #constaints
    A=[[-1,1,-1,1,0,0,0,0,0],[-1,-1,1,1,0,0,0,0,0],[-1,1,1,-1,0,0,0,0,0],[1,1,1,1,0,0,0,0,0]] #3 linkage equations + maintain reasonable length 
    b=[0,0,0,0]
    ub=[np.inf,np.inf,np.inf,200]
    constraints=LinearConstraint(A,lb=b,ub=ub)

    result = minimize(loss_function, params, args=(data,), method='SLSQP', constraints=[constraints])
    
    # Extract the fitted parameters
    fitted_params = result.x
    print("Fitted parameters:", fitted_params)

    linkPoints=LinkageFunction(1000,fitted_params)
    plt.plot(linkPoints[:,0],linkPoints[:,1])
    plt.plot(data[:,0],data[:,1])
    plt.show()

#pretty decent parameters if they're rotated: [   7.40564628   65.08352518   30.27464905   42.21452241   57.73587876 -9.1131747  -100.3958354   106.79478842]

###Next thing to do: directly include rotation in optimization parameters