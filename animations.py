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
