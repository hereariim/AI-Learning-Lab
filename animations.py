from manim import *
import numpy as np
class CNN(Scene):
    def construct(self):
        title=Text("Convolution et apprentissage",font_size=40).to_edge(UP)
        self.play(Write(title))
        x=np.zeros((5,5)); x[:,2]=1
        k=np.array([[.1,-.2,.1],[.1,.2,-.1],[.1,-.1,.1]])
        def grid(a):
            return VGroup(*[VGroup(Square(.55,fill_color=BLUE,fill_opacity=min(.8,abs(float(v))),stroke_width=1),Text(f"{v:.1f}",font_size=15)) for v in a.flat]).arrange_in_grid(rows=a.shape[0],cols=a.shape[1],buff=0)
        im=grid(x).shift(LEFT*4); kernel=grid(k); out=grid(np.zeros((3,3))).shift(RIGHT*4)
        self.play(FadeIn(im),FadeIn(kernel),FadeIn(out))
        box=SurroundingRectangle(VGroup(*[im[r*5+c] for r in range(3) for c in range(3)]),color=YELLOW,buff=0)
        self.play(Create(box))
        for r in range(3):
            for c in range(3):
                z=(x[r:r+3,c:c+3]*k).sum()
                self.play(box.animate.move_to(VGroup(*[im[(r+i)*5+c+j] for i in range(3) for j in range(3)])),run_time=.3)
                self.play(Transform(out[r*3+c][1],Text(f"{z:.1f}",font_size=15).move_to(out[r*3+c])),run_time=.2)
        self.play(FadeOut(box),FadeOut(im),FadeOut(out),kernel.animate.shift(LEFT*3))
        patch=x[:3,:3]; z=(patch*k).sum(); grad=(z-1)*patch
        eq=MathTex(r"L=\frac12(z-1)^2",r"\quad K'=K-\eta\nabla_K L").scale(.8).shift(RIGHT*2)
        self.play(Write(eq))
        self.play(Transform(kernel,grid(k-.2*grad).move_to(kernel)))
        self.wait(2)
class Regression(Scene):
    def construct(self):
        ax=Axes(x_range=[0,10,1],y_range=[0,16,2],x_length=9,y_length=5)
        x=np.arange(1,9); y=np.array([3,4.5,4.8,7,7.8,9.5,10,12.5])
        self.play(Create(ax),Write(Text("Quantité → prix",font_size=32).to_edge(UP)))
        self.play(FadeIn(VGroup(*[Dot(ax.c2p(a,b)) for a,b in zip(x,y)])))
        a,b=np.polyfit(x,y,1)
        l=ax.plot(lambda t:.5*t+1,color=RED)
        self.play(Create(l));self.play(Transform(l,ax.plot(lambda t:a*t+b,color=GREEN)),run_time=3);self.wait()
class Validation(Scene):
    def construct(self):
        ax=Axes(x_range=[0,50,10],y_range=[0,1.2,.2],x_length=9,y_length=5)
        self.play(Create(ax),Write(Text("Train et validation",font_size=32).to_edge(UP)))
        t=lambda x:.025+.9*np.exp(-x/10)
        v=lambda x:t(x)+.04+.0035*max(0,x-18)**1.5
        self.play(Create(ax.plot(t,color=BLUE)),Create(ax.plot(v,color=ORANGE)),run_time=4)
        self.wait(2)

def stage(label,color):
    return VGroup(RoundedRectangle(width=2.1,height=1.35,corner_radius=.15,fill_color=color,fill_opacity=.25),Text(label,font_size=22))
def pipeline(scene,title,labels,colors):
    scene.play(Write(Text(title,font_size=36).to_edge(UP)))
    nodes=VGroup(*[stage(l,c) for l,c in zip(labels,colors)]).arrange(RIGHT,buff=.48).scale(.85)
    for i,n in enumerate(nodes):
        if i:scene.play(GrowArrow(Arrow(nodes[i-1].get_right(),n.get_left(),buff=.08)),run_time=.45)
        scene.play(FadeIn(n),run_time=.6)
    return nodes
class EncoderClassifier(Scene):
    def construct(self):
        n=pipeline(self,"CNN : extraire puis classifier",["Image RGB","Convolutions","Encodeur","Pooling","Classes"],[BLUE,TEAL,TEAL,PURPLE,GREEN])
        self.play(Indicate(n[1]),Indicate(n[2]))
        self.play(Write(Text("Contours → textures → représentations",font_size=27).shift(DOWN*1.6)))
        self.play(Indicate(n[4]));self.wait(2)
class UNet(Scene):
    def construct(self):
        self.play(Write(Text("U-Net : prédire chaque pixel",font_size=36).to_edge(UP)))
        n=VGroup(*[stage(l,c) for l,c in zip(["Image","Encodeur","Bottleneck","Décodeur","Masque"],[BLUE,TEAL,PURPLE,TEAL,GREEN])]).scale(.85)
        for obj,xy in zip(n,[(-5,1),(-2.7,0),(0,-1.5),(2.7,0),(5,1)]):obj.move_to([*xy,0])
        for i,obj in enumerate(n):
            self.play(FadeIn(obj),run_time=.5)
            if i:self.play(GrowArrow(Arrow(n[i-1].get_center(),obj.get_center(),buff=.85)),run_time=.4)
        skip=CurvedArrow(n[1].get_top(),n[3].get_top(),angle=-TAU/4,color=YELLOW)
        self.play(Create(skip),Write(Text("Skip connection",font_size=24,color=YELLOW).shift(UP*1.6)))
        self.wait(2)
class YOLO(Scene):
    def construct(self):
        n=pipeline(self,"YOLO : localiser et classifier",["Image","Backbone","Neck","Tête","Boîtes"],[BLUE,TEAL,PURPLE,ORANGE,GREEN])
        boxes=VGroup(Rectangle(width=1.5,height=.8,color=GREEN),Text("oiseau",font_size=18,color=GREEN)).arrange(DOWN,buff=.1).shift(DOWN*2)
        self.play(Indicate(n[2]),Indicate(n[3]),Create(boxes));self.wait(2)
class Attention(Scene):
    def construct(self):
        self.play(Write(Text("Transformer : relations entre patches",font_size=36).to_edge(UP)))
        cells=VGroup(*[Square(.8,fill_color=BLUE,fill_opacity=.2) for _ in range(16)]).arrange_in_grid(4,4,buff=.05)
        self.play(Create(cells))
        self.play(cells[5].animate.set_fill(YELLOW,.8))
        arrows=VGroup(*[Line(cells[5].get_center(),c.get_center(),color=YELLOW,stroke_width=1+(i%4)) for i,c in enumerate(cells) if i!=5])
        self.play(Create(arrows));self.play(Write(Text("Attention : pondérer les relations",font_size=26).to_edge(DOWN)));self.wait(2)
