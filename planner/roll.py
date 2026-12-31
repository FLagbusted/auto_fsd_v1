"""The way the tracker will really drive. Frenet rollout (place s, side e, angle psi to the way, steering st) of nuPlan's lateral LQR (q 1 / 10 / 0, r 1, 10 steps of 0.1 s) and steering lag (0.05 s) at constant speed. -k0*a*a/2: nuPlan moves the car straight on within a step, so it drifts outward in curves (derived, not fitted; about 0 for a real car)."""
import math, numpy as np
WB=3.089;DT=.1;N=10;LAG=DT/(DT+.05);T_END=4.
class Roll:
    """way: .at(d) -> points, headings. Same interface back. d = distance from the car."""
    def __init__(s,way,v,x,y,h,st):
        s.w=way;X,H=way.at(np.array([0.]));c,k=math.cos(H[0]),math.sin(H[0]);dx,dy=x-X[0,0],y-X[0,1];e=-k*dx+c*dy;q=max(c*dx+k*dy,0.);psi=(h-H[0]+math.pi)%(2*math.pi)-math.pi
        n=int(round(T_END/DT));a=v*DT;b=a/WB;Be=a*b*DT*120;Bp=b*DT*45;den=Be*Be+10*Bp*Bp+1
        G=np.arange(0,q+v*(T_END+2)+4,.5);hh=np.unwrap(way.at(G)[1]);K=np.gradient(hh,G);K=np.convolve(np.pad(K,2,mode="edge"),np.ones(5)/5,"valid")      # curvature, mean over 2.5 m
        J=np.arange(N);S=[q];E=[e];P=[psi];D=[0.]
        for i in range(n):
            kp=np.interp(q+a*J,G,K);ze=e+a*N*psi+a*b*45*st-a*a*float((N-1-J)@kp);zp=psi+N*b*st-a*float(kp.sum());u=0. if v<=.2 else -(Be*ze+10*Bp*zp)/den
            k0=float(kp[0]);ds=a*math.cos(psi)/max(1-k0*e,.2);e+=a*math.sin(psi)-k0*a*a/2;psi+=a*math.tan(st)/WB-k0*ds;q+=ds;st=max(-math.pi/3,min(math.pi/3,st+LAG*DT*u));S.append(q);E.append(e);P.append(psi);D.append(D[-1]+a)
        s.D,s.S,s.E,s.P=map(np.array,(D,S,E,P));s.X,s.H=s.at(np.array([0.]))
    def at(s,d):
        d=np.asarray(d,float);q=np.interp(d,s.D,s.S)+np.maximum(d-s.D[-1],0);e=np.interp(d,s.D,s.E);p=np.where(d>s.D[-1],0.,np.interp(d,s.D,s.P));X,H=s.w.at(q);return X+e[...,None]*np.stack([-np.sin(H),np.cos(H)],-1),H+p
class Curve:
    """p's curve with a length L"""
    def __init__(s,way,L,x,y,h): s.w=way;X,H=way.at(np.array([0.]));c,k=math.cos(H[0]),math.sin(H[0]);s.off=-k*(x-X[0,0])+c*(y-X[0,1]);s.sl=math.tan(max(-.5,min(.5,(h-H[0]+math.pi)%(2*math.pi)-math.pi)));s.L=L
    def at(s,d):
        d=np.asarray(d,float);X,H=s.w.at(d);u=np.clip(d/s.L,0,1);y=s.off*(1-3*u**2+2*u**3)+s.sl*s.L*u*(1-u)**2;dy=s.off*(6*u*u-6*u)/s.L+s.sl*(1-u)*(1-3*u);return X+y[...,None]*np.stack([-np.sin(H),np.cos(H)],-1),H+np.arctan(dy)
