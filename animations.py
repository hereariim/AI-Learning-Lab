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

# Detailed pedagogical scenes, replacing the short introductory architecture scenes.
def apple_art(mask=False):
    fruit=VGroup(Circle(radius=.47,fill_color=WHITE if mask else RED,fill_opacity=1,stroke_width=0).shift(LEFT*.22),Circle(radius=.47,fill_color=WHITE if mask else RED,fill_opacity=1,stroke_width=0).shift(RIGHT*.22))
    if not mask: fruit.add(Line(UP*.35,UP*.72,color=GOLD,stroke_width=6),Ellipse(width=.45,height=.2,color=GREEN,fill_opacity=1).shift(UP*.65+RIGHT*.2))
    return VGroup(Square(1.7,fill_color=BLACK if mask else "#DCE7DF",fill_opacity=1,stroke_width=1),fruit)
def maps(n=3,size=1.1):
    return VGroup(*[Square(size,fill_color=TEAL,fill_opacity=.3,stroke_color=TEAL).shift(RIGHT*i*.12+UP*i*.12) for i in range(n)])
def caption(scene,text):
    t=Text(text,font_size=25).to_edge(DOWN)
    scene.play(FadeIn(t));return t
def arrow(a,b,color=WHITE):
    return Arrow(a.get_right(),b.get_left(),buff=.12,color=color)
class EncoderClassifier(Scene):
    def construct(self):
        self.play(Write(Text("CNN : encodeur + classificateur",font_size=38).to_edge(UP)))
        im=apple_art().shift(LEFT*5)
        self.play(FadeIn(im))
        filt=VGroup(*[VGroup(Square(.32,stroke_width=1),Text(str(v),font_size=13)) for v in [-1,0,1,-1,0,1,-1,0,1]]).arrange_in_grid(3,3,buff=0).move_to(im)
        self.play(FadeIn(filt));self.play(filt.animate.shift(RIGHT*.35),filt.animate.shift(DOWN*.2)) if False else self.play(filt.animate.shift(RIGHT*.35+DOWN*.2))
        f=maps().shift(LEFT*2.7);self.play(FadeOut(filt),GrowArrow(arrow(im,f)),FadeIn(f))
        t=caption(self,"Le filtre extrait une carte de caractéristiques.");self.wait();self.play(FadeOut(t))
        layers=VGroup(f,maps(4,.85).shift(LEFT*.7),maps(5,.6).shift(RIGHT*1.1))
        for a,b in zip(layers,layers[1:]):self.play(GrowArrow(arrow(a,b)),FadeIn(b))
        enc=SurroundingRectangle(layers,color=TEAL,buff=.25);self.play(Create(enc),Write(Text("Encodeur",font_size=24,color=TEAL).next_to(enc,UP)))
        head=stage("Classificateur",PURPLE).scale(.8).shift(RIGHT*3.1)
        result=VGroup(Text("Pomme",font_size=25,color=GREEN),Text("0,92",font_size=24)).arrange(DOWN).shift(RIGHT*5.4)
        self.play(GrowArrow(arrow(layers[-1],head)),FadeIn(head));self.play(GrowArrow(arrow(head,result)),FadeIn(result))
        t=caption(self,"Exemple de prédiction : classe pomme.");self.wait();self.play(FadeOut(t))
        t=caption(self,"Erreur → rétropropagation → mise à jour des filtres")
        for obj in [head,*reversed(list(layers))]:self.play(Indicate(obj,color=YELLOW),run_time=.6)
        self.wait(2)
class UNet(Scene):
    def construct(self):
        self.play(Write(Text("U-Net : segmentation pixel par pixel",font_size=36).to_edge(UP)))
        im=apple_art().scale(.8).move_to([-5.4,1,0]);out=apple_art(True).scale(.8).move_to([5.4,1,0])
        n=VGroup(maps(2,1.1),maps(3,.8),maps(4,.55),maps(3,.8),maps(2,1.1))
        for o,xy in zip(n,[(-3.5,1),(-1.9,-.3),(0,-1.5),(1.9,-.3),(3.5,1)]):o.move_to([*xy,0])
        self.play(FadeIn(im))
        seq=[im,*n,out]
        for a,b in zip(seq,seq[1:]):self.play(GrowArrow(Arrow(a.get_center(),b.get_center(),buff=.65)),FadeIn(b),run_time=.65)
        for a,b in [(n[0],n[4]),(n[1],n[3])]:self.play(Create(CurvedArrow(a.get_top(),b.get_top(),angle=-PI/3,color=YELLOW)))
        t=caption(self,"Encodeur → décodeur ; les connexions préservent les détails.");self.wait();self.play(FadeOut(t))
        t=caption(self,"Comparer le masque prédit au masque annoté.")
        for o in reversed(list(n)):self.play(Indicate(o,color=YELLOW),run_time=.5)
        self.wait(2)
class YOLO(Scene):
    def construct(self):
        self.play(Write(Text("YOLO : détecter les objets",font_size=38).to_edge(UP)))
        im=apple_art().shift(LEFT*5)
        n=VGroup(maps(3,1),maps(4,.8),stage("Neck",PURPLE).scale(.75),stage("Tête",ORANGE).scale(.75))
        for o,x in zip(n,[-2.8,-1,1.1,3]):o.shift(RIGHT*x)
        self.play(FadeIn(im))
        seq=[im,*n]
        for a,b in zip(seq,seq[1:]):self.play(GrowArrow(arrow(a,b)),FadeIn(b),run_time=.6)
        result=apple_art().scale(.85).shift(RIGHT*5.3);box=SurroundingRectangle(result[1],color=GREEN,buff=.05);label=Text("Pomme 0,92",font_size=16,color=GREEN).next_to(box,UP,buff=.05)
        self.play(GrowArrow(arrow(n[-1],result)),FadeIn(result),Create(box),Write(label))
        t=caption(self,"Backbone : features ; neck : fusion ; tête : classe et boîte.");self.wait();self.play(FadeOut(t))
        t=caption(self,"Erreur de localisation et de classe : mise à jour du réseau.")
        for o in reversed(list(n)):self.play(Indicate(o,color=YELLOW),run_time=.5)
        self.wait(2)
