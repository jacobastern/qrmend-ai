// Shared with the Android overlay. All coordinates are CSS pixels, except the
// mark itself, which uses the original 580 × 340 logo's coordinate system.
(() => {
  const tau = Math.PI * 2;
  const mix = (a, b, t) => a + (b - a) * t;
  function ease(t, a, b) {
    const v = Math.min(1, Math.max(0, (t-a)/(b-a)));
    return v*v*(3-2*v);
  }
  function stops(g, colors) {
    colors.forEach((c,i) => g.addColorStop(i/(colors.length-1),c));
    return g;
  }

  // The actual qr-angel.net mark, one 21-bit row per number (mask 3).
  const rows = [2086527,1070401,1525341,1529949,1525853,1067073,2086271,6144,1499211,1156599,521583,1085872,2052672,5782,2087160,1071516,1523758,1530690,1531724,1065169,2086628];
  const plate = document.createElement('canvas');
  plate.width = plate.height = 552;
  const ink = plate.getContext('2d');
  ink.fillStyle = 'white';
  function rounded(x,y,size,r) {
    if(ink.roundRect) ink.roundRect(x,y,size,size,r);
    else ink.rect(x,y,size,size);
  }
  ink.beginPath(); rounded(0,0,552,26); ink.fill();
  ink.translate(24,24);
  ink.fillStyle = stops(ink.createLinearGradient(0,0,482,498),['#041e45','#08376b','#135b99']);
  ink.beginPath();
  rows.forEach((bits,y) => {
    for(let x=0;x<21;x++) {
      if ((x<7 && (y<7 || y>=14)) || (x>=14 && y<7)) continue;
      if (bits & (1 << (20-x))) rounded(24*x,24*y,24,3);
    }
  });
  for(const [x,y] of [[0,0],[0,336],[336,0]]) {
    rounded(x,y,168,30);
    rounded(x+24,y+24,120,20);
    rounded(x+48,y+48,72,13);
  }
  ink.fill('evenodd');

  // Each feather is a pair of cubic curves from the joint to the tip and
  // back. Proximal controls follow the shoulder; the tips trail the downbeat.
  const plumage = [
    [124,-10, 125,-82, 218,-52, 275,-139, 285,-21, 176,-48, 124,5],
    [124,10, 145,-27, 214,-4, 267,-49, 258,53, 165,19, 124,57],
    [124,45, 159,16, 185,53, 238,34, 218,106, 159,71, 124,95],
    [124,83, 142,62, 160,82, 191,95, 175,120, 128,131, 124,108],
  ];
  const featherColors = [
    ['#b3faff','#58d2ec','#238ebf'], ['#7be3f7','#3db6dc','#14669f'],
    ['#55c6e8','#278ac0','#114b87'], ['#47b9de','#1b76af','#0b396d'],
  ];

  function halo(ctx, x, y, radius, phase, turn, bank) {
    ctx.save();
    ctx.translate(x,y);
    ctx.rotate(bank);
    ctx.scale(radius,radius*(.333+.062*Math.sin(turn)));
    const glow = stops(ctx.createRadialGradient(0,0,.55,0,0,1.29),['#4ecbff00','#49d9ff52','#4ecbff00']);
    ctx.fillStyle = glow; ctx.fillRect(-1.3,-1.3,2.6,2.6);
    function ring(offset, fill) {
      ctx.beginPath();ctx.arc(0,offset,1,0,tau);ctx.moveTo(.77,offset);
      ctx.ellipse(0,offset,.77,.57,0,0,tau);ctx.fillStyle=fill;ctx.fill('evenodd');
    }
    ring(.085,stops(ctx.createLinearGradient(0,-1,0,1),['#41acd2','#0872b0','#2487bc']));
    const light = ctx.createConicGradient ? ctx.createConicGradient(phase,0,0) : ctx.createLinearGradient(-Math.cos(phase),-Math.sin(phase),Math.cos(phase),Math.sin(phase));
    for(const [at,c] of [[0,'#ffffff'],[.06,'#8dedff'],[.29,'#1997cc'],[.47,'#49cee8'],[.55,'#ddffff'],[.68,'#4fcaed'],[.82,'#158ac5'],[.95,'#64edff'],[1,'#ffffff']]) light.addColorStop(at,c);
    ring(0,light);
    ctx.beginPath();ctx.ellipse(0,0,.967,.94,0,phase-.62,phase+.37);
    ctx.strokeStyle='#ffffffcf';ctx.lineWidth=.043;ctx.stroke();
    ctx.restore();
  }

  function paint(ctx,w,h,origin,phase,t) {
    const [x0,y0,r0] = origin;
    if (t<=0) { halo(ctx,x0,y0,r0,phase,0,0); return; }
    const rise=ease(t,0,550), assemble=ease(t,65,430), fly=ease(t,470,1320);
    const dive=ease(t,1060,1540), pass=ease(t,1230,1550);
    const bank=.12*Math.sin(fly*tau)-.16*dive;
    const turn=5.48*fly+.26*dive, cos=Math.cos(turn), sin=Math.sin(turn);
    const scale=mix(r0/111,Math.min(w/652,h/535,1.07),rise)*(1+.47*fly+1.35*dive);
    const x=mix(x0,w*.5,rise)-dive*(w*.57+125*scale);
    const y=mix(y0+r0*125/111,h*.51,rise)-Math.sin(fly*Math.PI)*h*.064+dive*h*.12;
    function project(u,v,z=0) {
      const px=u*cos+z*sin, depth=-u*sin+z*cos;
      const s=scale*760/(760-depth);
      return [x+s*(px*Math.cos(bank)-v*Math.sin(bank)),y+s*(v*Math.cos(bank)+px*Math.sin(bank)),s];
    }
    // White atmospheric light separates the mark from the UI during takeoff.
    ctx.fillStyle=`rgba(242,250,255,${.91*ease(t,0,440)*(1-ease(t,1580,1840))})`;
    ctx.fillRect(0,0,w,h);
    const [hx,hy,hs]=project(0,-125);
    if(t<1550) halo(ctx,hx,hy,111*hs,phase,turn,bank);
    const beat=(t-310)/450*tau;
    function wing(side) {
      for(let i=3;i>=0;i--) {
        const f=plumage[i];
        const points=[];
        const angle=beat-.26*i+(side<0?.15:0);
        for(let j=0;j<7;j++) {
          const d=(f[j*2]-124)/151;
          const flap=Math.sin(angle-d*.77+1.1);
          const span=d*(.22+.78*ease(t,90+i*24,440+i*24));
          const u=side*(124+151*span*(.88+.12*flap));
          const v=f[j*2+1]+d*(36*(1-flap)+67*(1-assemble));
          const point=project(u,v,span*(91*Math.cos(angle-d*.77)+28));
          points.push(point[0],point[1]);
        }
        if (side===1 && pass>0) {
          // At close range the camera crosses the leading wing. Continue the
          // very same seven control points into lens space, then off the left.
          const trail=ease(t,1630+i*47,2010+i*47);
          const lift=(i-1.5)*.34+.5-.11*ease(t,1490,2030);
          const near=[-.65,.04, -.08,-.29, .78,-.18, 1.63,-.68, 1.5,.14, .44,.32, -.65,.55];
          for(let j=0;j<14;j+=2) {
            points[j]=mix(points[j],w*(near[j]-2.35*trail),pass);
            points[j+1]=mix(points[j+1],h*(near[j+1]+lift+.17*trail),pass);
          }
        }
        const [ax,ay,bx,by,cx,cy,tx,ty,ex,ey,fx,fy,gx,gy]=points;
        const path=new Path2D();path.moveTo(ax,ay);path.bezierCurveTo(bx,by,cx,cy,tx,ty);
        path.bezierCurveTo(ex,ey,fx,fy,gx,gy);path.closePath();
        const gradient=ctx.createLinearGradient(tx,ty,ax,gy);
        ctx.fillStyle=stops(gradient,featherColors[i]);ctx.fill(path);
        ctx.save();ctx.clip(path);
        const glint=ctx.createLinearGradient(ax,ay,tx,ty);
        const shine=.5+.41*Math.sin(angle*.56);
        glint.addColorStop(0,'#ffffff00');glint.addColorStop(shine,'#ffffff44');glint.addColorStop(1,'#ffffff00');
        ctx.fillStyle=glint;ctx.fill(path);
        ctx.beginPath();ctx.moveTo(ax,ay);ctx.bezierCurveTo(bx,by,cx,cy,tx,ty);
        ctx.lineWidth=scale*3+pass*5;ctx.strokeStyle='#ddfcffbf';ctx.stroke();
        ctx.beginPath();ctx.moveTo(ax,ay);ctx.bezierCurveTo(fx,fy,cx,cy,tx,ty);
        ctx.strokeStyle='#e9ffff40';ctx.lineWidth=scale*1.6;ctx.stroke();
        ctx.restore();
      }
    }
    function qr() {
      ctx.save();ctx.translate(x,y);ctx.rotate(bank);
      ctx.scale(scale,scale);ctx.translate(0,15*(1-assemble));
      // Slice the texture along its vertical axis for a perspective-correct turn.
      const facing=cos<0?-1:1;
      ctx.scale(facing,1);
      for(let i=0;i<46;i++) {
        const u=i*5-115, k=760/(760+u*sin), k2=760/(760+(u+5)*sin);
        ctx.drawImage(plate,i*12,0,12,552,u*Math.abs(cos)*k,-70*k,Math.abs(cos)*((u+5)*k2-u*k)+.4/scale,230*k);
      }
      ctx.restore();
    }
    ctx.globalAlpha=assemble;
    if(t>=1550) wing(1);
    else if (sin>0) { wing(1);qr();wing(-1); } else { wing(-1);qr();wing(1); }
    ctx.globalAlpha=1;
  }

  window.angelFlight = (canvas, anchor, onCover, onEnd) => {
    const ctx=canvas.getContext('2d');
    let frame, origin, start, covered=false, released=false, active=true;
    function stop() { active=false;cancelAnimationFrame(frame);canvas.hidden=true; }
    function tick(now) {
      const w=canvas.clientWidth,h=canvas.clientHeight;
      const ratio=Math.min(devicePixelRatio,2,Math.sqrt(2400000/(w*h)));
      const t=start===undefined?0:Math.max(0,now-start);
      if ((released && t>=2170) || (covered && t>4000)) {stop();onEnd();return;}
      const W=Math.round(w*ratio),H=Math.round(h*ratio);
      if (canvas.width!==W || canvas.height!==H) {canvas.width=W;canvas.height=H;}
      ctx.setTransform(ratio,0,0,ratio,0,0);
      if (origin && !t) ctx.clearRect(origin[0]-origin[2]*1.4,origin[1]-origin[2],origin[2]*2.8,origin[2]*2);
      else ctx.clearRect(0,0,w,h);
      if (!origin || !t) origin=anchor();
      const time=!released ? Math.min(t,1580) : t;
      paint(ctx,w,h,origin,now*tau/1260,time);
      if(time>=1550 && !covered) {
        covered=true;
        onCover(() => { released=true; start=performance.now()-1580; });
      }
      if(active) frame=requestAnimationFrame(tick);
    }
    canvas.hidden=false;
    frame=requestAnimationFrame(tick);
    return {stop, launch() {origin=anchor();start=performance.now();}};
  };
})();
