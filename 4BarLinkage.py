from turtle import bgcolor
import numpy as np
from scipy.optimize import fsolve 
import matplotlib.pyplot as plt


#Declaring variables 
'''[u,v,r]=[0,0,20]
[p,q,s]=[40,0,30]
[c,h]=[40,0]
e=c/2'''




def CouplePoint(BGuess,steps,params): #generates linkage path based on inputs and assigns it to CS
    [r,c,s,p,q,u,v,e]=params
    [h]=[0]
    A=np.zeros(2)
    B=np.zeros(2)
    C=np.zeros(2)
    thetaS = np.empty((steps,1))
    stepdiff = np.empty((steps,2))    
    ex = np.empty((steps,1))
    CS=np.empty((steps,2))  
    for x in range(0,round(steps/2)):
        ex[x]=x
        theta = np.pi/2+np.pi*2*x/((steps-1))
        theta = theta%(2*np.pi)
        thetaS[x]=theta
        A[0]=u+r*np.cos(theta)
        A[1] = v+r*np.sin(theta)
        def Bfunc(B):
            return  [((p+u)-B[0])**2+((q+v)-B[1])**2-s**2,(A[0]-B[0])**2+(A[1]-B[1])**2-c**2]
        B = fsolve(Bfunc,BGuess)
        stepdiff[x,:] = BGuess-B
        C[0]=A[0]+1/c*((B[0]-A[0])*e+(A[1]-B[1])*h)
        C[1]=A[1]+1/c*((B[1]-A[1])*e+(A[0]+B[0])*h)
        CS[x,0]=C[0]
        CS[x,1]=C[1]
        BGuess = B
    return CS



def ellipPoints(n,x1,x2,a,b,h,k,yneg): 
    points=np.empty((n,2))
    points[:,0]=np.linspace(x1,x2,n)
    points[:,1]=np.sqrt((1-((points[:,0]-h)/a)**2))*b+k
    if yneg==False: #if y points are negative, to avoid having to use nonlinear solver update: made false so it is flipped
        points[:,1]=-points[:,1]
    return points


'''def OptimizeVar(OpVar,SPer,OpSteps):
      j=OpVar
      SRan = (OpVar*(1.2-SPer)-OpVar*(1-SPer))/OpSteps
      for x in range(0,OpSteps):
        OpVar=j+SRan*OpSteps
        BGuess = [c,s] #guess assuming the output link is straight up
        CouplePoint(BGuess)
        plt.plot(CS[:,0],CS[:,1],label=OpVar)'''

def OpLinkage(steps,paramIC,Range,paramSteps):
    minCSDiff=np.inf
    totalTrials=1
    for paramVals in paramSteps:
        totalTrials*=paramVals
    trialsComplete=0
    i=1
    for r in np.linspace(paramIC[0]-Range[0]/2,paramIC[0]+Range[0]/2,paramSteps[0]):
        for c in np.linspace(paramIC[1]-Range[1]/2,paramIC[1]+Range[1]/2,paramSteps[1]):
            for s in np.linspace(paramIC[2]-Range[2]/2,paramIC[2]+Range[2]/2,paramSteps[2]):
                for p in np.linspace(paramIC[3]-Range[3]/2,paramIC[3]+Range[3]/2,paramSteps[3]):
                    for q in np.linspace(paramIC[4]-Range[4]/2,paramIC[4]+Range[4]/2,paramSteps[4]):
                        for u in np.linspace(paramIC[5]-Range[5]/2,paramIC[5]+Range[5]/2,paramSteps[5]):
                            for v in np.linspace(paramIC[6]-Range[6]/2,paramIC[6]+Range[6]/2,paramSteps[6]):  
                                for e in np.linspace(paramIC[7]-Range[7]/2,paramIC[7]+Range[7]/2,paramSteps[7]):     
                                    pseudoP=np.sqrt(p**2+q**2)
                                    T1=pseudoP+c-s-r
                                    T2=s+pseudoP-c-r
                                    T3=c+s-pseudoP-r
                                    if T1>0 and T2>0 and T3>0:
                                        BGuess=[p,s]
                                        params=[r,c,s,p,q,u,v,e]
                                        CS=CouplePoint(BGuess,steps,params)
                                        #cLength = sum([r,p,q,s,c]) 
                                        CSDiff=np.mean(abs(CS-CS0))
                                        CSDiff=np.mean(CSDiff) 
                                        if CSDiff < minCSDiff:
                                            OpCS = CS
                                            OpParams = params
                                            minCSDiff = CSDiff
                                            print('new best config')
                                    trialsComplete+=1
                                    if trialsComplete>=i*totalTrials/10:
                                        i+=1
                                        print('***')
                                        print(trialsComplete/totalTrials)
                                        print('***')
    return [OpCS,OpParams]

if __name__ == "__main__":
    steps=1000
    paramIC=[10.0, 25.0, 20.0, 20.0, -2.5, -2.5, -2.5, 12.5]
    #defaul params: [20,40,30,40,0,0,0,20]
    #Approximate best convergence: [6.0, 37.5, 275.0, 305.0, -25.0, 0.0, 0.0, 15.0]
    #Intuitively best result (rotate 90 degrees) [10.0, 25.0, 20.0, 20.0, -2.5, -2.5, -2.5, 12.5]
    Range=[5,5,5,5,5,5,5,5]
    #defaul range: [20,40,30,40]
    #Approximate best range: [2,5,10,10,5,5,5,10]
    paramSteps=[1,1,1,1,1,1,1,1,1]
    #[3,3,3,3,3,3,3,3]
    #Approximate paramsteps: [1,3,3,3,3,3,3,3]
    CS0 = np.empty((steps,2)) #points to optimize for 
    #CS0=np.concatenate((ellipPoints(100,0,-1.74,1.74,3.42,0,0,False),ellipPoints(263,-1.74,0,1.74,9.96,0,0,True),ellipPoints(365,0,9.85,9.85,9.96,0,0,True),ellipPoints(272,9.85,0,9.85,3.42,0,0,False)),axis=0) #number of points calculated based on size of ellipse
    CS0=np.concatenate((ellipPoints(263,0,-1.74,1.74,9.96,0,0,True),ellipPoints(100,-1.74,0,1.74,3.42,0,0,False),ellipPoints(272,0,9.85,9.85,3.42,0,0,False),ellipPoints(365,9.85,0,9.85,9.96,0,0,True),),axis=0) #number of points calculated based on size of ellipse

    #above is  concactonated starting in quad 2, then moving clockwise, see demsmos page for correct graph + calculations: https://www.desmos.com/calculator/o5p2qr5nh2
    [OpCS,OpParams]=OpLinkage(steps,paramIC,Range,paramSteps)
    print(OpParams)
    BGuess=[OpParams[3],OpParams[2]]
    CouplePoint(BGuess,steps,OpParams)           
    plt.plot(OpCS[:,0],OpCS[:,1])
    plt.plot(CS0[:,0],CS0[:,1])
    plt.show()

'''Approximate best params found so far using below configuration:[8.25, 33.0, 25.0, 49.0]
    steps=1000
    paramIC=[8.25, 33.0, 25, 49.0]
    Range=[3,30,20,40]
    paramSteps=[5,5,5,5]'''