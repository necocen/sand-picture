// The record of the bed's layers as they were laid, coupled with the two-layer
// BCRE / Makse-Cizeau-Stanley (1997 PRL 78, 3298; 1998 PRE 58, 3357; Cizeau et
// al. 1999 PRE 59, 4408) rolling layer R = (R_fine, R_coarse) riding atop the
// frozen static bed height h_static. Every grain in R physically resides in the
// top cells of `cells.bed` above h_static, keeping mass conservation exact.

// Per column: [0] = (recorded total height in cells, time in s),
// [1] = (R_fine, R_coarse) rolling solid in cell volumes,
// [2] = (time a large drop began, frozen static bed height h_static in cells),
// then one (coarse share, time) per slice from the floor up.
@group(0) @binding(12) var<storage,read_write> strata:array<vec2<f32>>;
const STRATA_RES:u32=8u;
const STRATA_HEADER:u32=3u;
// Seconds a record outlasts a fall of its bed by more than a cell: a column
// released for lost floor contact is usually captured again in place.
const STRATA_HOLD:f32=1.;
// Makse species-on-substrate critical slopes (th21 < th11 < th22 < th12)
// derived from SPECIES_FRICTION = (0.32, 0.60), 3D tetrahedral sphere-pocket
// geometry for white grit+flour (~80 um) vs coarse chromite (185 um, Rd=2.31),
// and Hele-Shaw wall friction KINETIC_FRICTION * d_roll / PLATE_GAP (~0.112).
const MAKSE_TH21:f32=0.388;
const MAKSE_TH11:f32=0.432;
const MAKSE_TH22:f32=0.712;
const MAKSE_TH12:f32=0.926;
// Submerged rolling-layer speed (m/s) and pocket-encounter exchange rate
// gamma = ROLL_SPEED / d_mean (~81.4 /s; zero free parameters).
const ROLL_SPEED:f32=0.012;
// Bed-surface roughness interaction depth (~0.55 mm ~ 3 coarse diameters;
// Cizeau, Makse & Stanley 1999, PRE 59, 4408).
const BED_ROUGHNESS_SLICES:u32=4u;

fn strata_base(x:u32)->u32{return x*(STRATA_HEADER+cfg.ny*STRATA_RES);}
// The solid (cell volumes) one slice of cell c's bed holds at its packing.
fn slice_solid(c:Cell)->f32{
    let solid=max(c.bed.x,0.)+max(c.bed.y,0.);if solid<=0.||c.bed.z<=0.{return 0.;}
    return solid/c.bed.z/f32(STRATA_RES);
}
// The grains (fine, coarse) that the slices of column x's row y hold below
// the record's height `recorded` (in slices), at the cell's packing and at
// most the cell's grains. A slice the height cuts holds its part.
fn recorded_grains(x:u32,y:u32,recorded:f32)->vec2<f32>{
    let c=cells[y*cfg.nx+x];let slice=slice_solid(c);if slice<=0.{return vec2<f32>(0.);}
    let base=strata_base(x)+STRATA_HEADER;var held=vec2<f32>(0.);
    for(var k=y*STRATA_RES;k<(y+1u)*STRATA_RES&&f32(k)<recorded;k++){
        let part=min(1.,recorded-f32(k));let coarse=strata[base+k].x;held+=part*slice*vec2<f32>(1.-coarse,coarse);
    }
    let amount=held.x+held.y;let solid=max(c.bed.x,0.)+max(c.bed.y,0.);
    if amount>solid{held*=solid/amount;}
    return held;
}
// The grains (fine, coarse) of the top `amount` (cell volumes of solid) of
// column x's bed, last laid first: what the cells hold beyond the record
// (laid since it was written), then the record's slices from the top down.
fn peel(x:u32,amount:f32)->vec2<f32>{
    var left=amount;var taken=vec2<f32>(0.);if left<=0.{return taken;}
    let recorded=strata[strata_base(x)].x*f32(STRATA_RES);let base=strata_base(x)+STRATA_HEADER;
    let top=min(u32(terrain[x].y)+1u,cfg.ny-1u);
    for(var row=0u;row<=top;row++){
        let y=top-row;let c=cells[y*cfg.nx+x];let slice=slice_solid(c);if slice<=0.{continue;}
        let held=recorded_grains(x,y,recorded);
        let fresh=max(max(c.bed.xy,vec2<f32>(0.))-held,vec2<f32>(0.));let laid=fresh.x+fresh.y;
        if laid>0.{let t=min(left,laid);taken+=fresh*(t/laid);left-=t;if left<=0.{return taken;}}
        let all=held.x+held.y;if all<=0.{continue;}
        var nominal=0.;
        for(var k=y*STRATA_RES;k<(y+1u)*STRATA_RES&&f32(k)<recorded;k++){nominal+=min(1.,recorded-f32(k))*slice;}
        let scale=all/max(nominal,1e-30);
        for(var j=0u;j<STRATA_RES;j++){
            let k=(y+1u)*STRATA_RES-1u-j;if f32(k)>=recorded{continue;}
            let part=min(1.,recorded-f32(k))*slice*scale;let coarse=strata[base+k].x;
            let t=min(left,part);taken+=t*vec2<f32>(1.-coarse,coarse);left-=t;if left<=0.{return taken;}
        }
    }
    return taken;
}
fn coarse_share(grains:vec2<f32>,otherwise:f32)->f32{
    if grains.x+grains.y<=0.{return otherwise;}return grains.y/(grains.x+grains.y);
}
// Unfrozen rolling + freshly captured grains (fine, coarse) residing in column
// x's `cells.bed` strictly above the frozen static height `h_static` (cells).
fn excess_above_static(x:u32,h_static:f32)->vec2<f32>{
    let rec=h_static*f32(STRATA_RES);
    let y0=min(u32(floor(max(h_static,0.))),cfg.ny-1u);
    let y1=min(u32(terrain[x].y)+1u,cfg.ny-1u);
    if y0>y1{return vec2<f32>(0.);}
    var ex=vec2<f32>(0.);
    for(var y=y0;y<=y1;y++){
        let c=cells[y*cfg.nx+x];
        if c.bed.z<=0.{continue;}
        let g=max(c.bed.xy,vec2<f32>(0.));
        if y==y0{ex+=max(g-recorded_grains(x,y,rec),vec2<f32>(0.));}
        else{ex+=g;}
    }
    return ex;
}
// Write a uniform composition `share` and timestamp `time` into slices from
// `lo_h` to `hi_h` (cells), blending any partially filled starting slice.
fn write_strata_range(base:u32,lo_h:f32,hi_h:f32,share:f32,time:f32,blend_partial:bool){
    let lo=lo_h*f32(STRATA_RES);
    let hi=min(hi_h*f32(STRATA_RES),f32(cfg.ny*STRATA_RES));
    if hi<=lo{return;}
    for(var k=u32(floor(lo));f32(k)<hi;k++){
        let start=max(lo,f32(k));
        let fill=min(hi,f32(k+1u))-start;
        if fill<=0.{continue;}
        var slice=vec2<f32>(share,time);
        if blend_partial{
            let kept=start-f32(k);
            if kept>0.{slice=(kept*strata[base+STRATA_HEADER+k]+fill*slice)/(kept+fill);}
        }
        strata[base+STRATA_HEADER+k]=slice;
    }
}
// Read the bed surface coarse share averaged over BED_ROUGHNESS_SLICES below
// `h_static` (cells), representing the surface roughness felt by rolling grains.
fn bed_surface_coarse(base:u32,h_static:f32,fallback:f32)->f32{
    let hs=h_static*f32(STRATA_RES);
    if hs<=0.5{return fallback;}
    let kt=min(u32(ceil(hs))-1u,cfg.ny*STRATA_RES-1u);
    var sum=0.;
    var cnt=0u;
    for(var j=0u;j<BED_ROUGHNESS_SLICES;j++){
        if j>kt{break;}
        sum+=clamp(strata[base+STRATA_HEADER+kt-j].x,0.,1.);
        cnt+=1u;
    }
    if cnt==0u{return fallback;}
    return sum/f32(cnt);
}
// Updates the strata record and runs symmetric Makse-Cizeau-Stanley BCRE
// capture/erosion between the frozen static bed (`h_static`) and the unfrozen
// rolling layer `R = (R_fine, R_coarse)` riding above it.
@compute @workgroup_size(128) fn record_strata(@builtin(global_invocation_id) id:vec3<u32>){
    let x=id.x;if x>=cfg.nx{return;}let base=strata_base(x);
    let header=strata[base];let hold=strata[base+2u].x;
    let height=clamp(terrain[x].x,0.,f32(cfg.ny));let time=header.y+cfg.dt;
    if height<header.x-1.{
        // A large drop: the record is kept for STRATA_HOLD.
        if hold==0.{strata[base+2u]=vec2<f32>(time,strata[base+2u].y);strata[base]=vec2<f32>(header.x,time);return;}
        if time-hold<STRATA_HOLD{strata[base]=vec2<f32>(header.x,time);return;}
    }
    // Under sideways tilt or shake, flush any rolling layer straight into the
    // static bed record as in the baseline model.
    if abs(cfg.lateral)>.5{
        if height>header.x{
            let lo=header.x*f32(STRATA_RES);let hi=min(height*f32(STRATA_RES),f32(cfg.ny*STRATA_RES));
            var row=cfg.ny;var share=.5;
            for(var k=u32(floor(lo));f32(k)<hi;k++){
                let start=max(lo,f32(k));let fill=min(hi,f32(k+1u))-start;if fill<=0.{continue;}
                let y=k/STRATA_RES;
                if y!=row{
                    row=y;let c=cells[y*cfg.nx+x];let grains=max(c.bed.xy,vec2<f32>(0.));
                    share=coarse_share(max(grains-recorded_grains(x,y,lo),vec2<f32>(0.)),coarse_share(grains,.5));
                }
                var slice=vec2<f32>(share,time);
                let kept=start-f32(k);
                if kept>0.{slice=(kept*strata[base+STRATA_HEADER+k]+fill*slice)/(kept+fill);}
                strata[base+STRATA_HEADER+k]=slice;
            }
        }
        strata[base]=vec2<f32>(height,time);strata[base+1u]=vec2<f32>(0.);strata[base+2u]=vec2<f32>(0.,height);
        return;
    }
    // Recover frozen static bed height (backward-compatible with dumps where
    // header[2].y was zero).
    var h_static=strata[base+2u].y;
    let prev_r=max(strata[base+1u],vec2<f32>(0.));
    if h_static<=0.&&header.x>0.&&prev_r.x+prev_r.y<=0.{h_static=header.x;}
    h_static=clamp(h_static,0.,height);

    // Exact rolling + newly captured grains residing above h_static in cells.bed.
    var r=vec2<f32>(0.);
    if height>0.{r=excess_above_static(x,h_static);}
    let r_tot=r.x+r.y;

    // Downhill slope magnitude from column x (0 at a valley bottom or side wall,
    // which nucleates the uphill Makse stopping kink).
    let hl=select(height,terrain[select(0u,x-1u,x>0u)].x,x>0u);
    let hr=select(height,terrain[min(x+1u,cfg.nx-1u)].x,x+1u<cfg.nx);
    let slope=max(0.,max(height-hl,height-hr));

    let c_b=bed_surface_coarse(base,h_static,coarse_share(r,.45));
    let th1=mix(MAKSE_TH11,MAKSE_TH12,c_b);
    let th2=mix(MAKSE_TH21,MAKSE_TH22,c_b);
    let d_mean=.5*(GRAIN_DIAMETER.x+GRAIN_DIAMETER.y);
    let gam_dt=(ROLL_SPEED/d_mean)*cfg.dt;

    if r_tot>1e-12{
        var ero1=0.;var ero2=0.;
        let r_eff=min(r_tot,.4*BED_PACKING);
        if slope>th1&&h_static>1.{ero1=min(.06*BED_PACKING,gam_dt*(slope-th1)*r_eff*(1.-c_b));}
        if slope>th2&&h_static>1.{ero2=min(.06*BED_PACKING,gam_dt*(slope-th2)*r_eff*c_b);}
        let ero=ero1+ero2;
        if ero>0.{
            let dh_e=min(h_static,ero/BED_PACKING);
            // Lowering h_static exposes frozen slices into the rolling inventory R.
            let h_new=h_static-dh_e;
            // Re-read exact solid above h_new so R stays exact with cells.bed.
            h_static=h_new;
            r=excess_above_static(x,h_static);
        }
        var dep1=0.;var dep2=0.;
        if slope<th1{dep1=r.x*(1.-exp(-gam_dt*(th1-slope)));}
        if slope<th2{dep2=r.y*(1.-exp(-gam_dt*(th2-slope)));}
        let dep=dep1+dep2;
        if dep>1e-12{
            let h_next=min(height,h_static+dep/BED_PACKING);
            write_strata_range(base,h_static,h_next,dep2/dep,time,true);
            h_static=h_next;
            r=max(r-vec2<f32>(dep1,dep2),vec2<f32>(0.));
        }
    }
    // Fill live display slices strictly above the frozen partial slice so the
    // frozen slice at floor(h_static * STRATA_RES) is never overwritten while
    // the renderer still sees the complete height seamlessly.
    let next_sl=ceil(h_static*f32(STRATA_RES))/f32(STRATA_RES);
    if height>next_sl+1e-6{
        write_strata_range(base,next_sl,height,coarse_share(r,c_b),time,false);
    }
    strata[base]=vec2<f32>(height,time);
    strata[base+1u]=r;
    strata[base+2u]=vec2<f32>(0.,h_static);
}
// A turn lifts the bed off the floor and the next update releases it: the
// record starts again from the floor and its clock from zero (only the order
// of the times within one drainage matters, and a clock counting for days
// would stop advancing in f32). Slices above the height are never read.
@compute @workgroup_size(128) fn clear_strata(@builtin(global_invocation_id) id:vec3<u32>){
    let x=id.x;
    if x<MAX_SIDE{
        terrain[x]=vec4<f32>(0.);
        terrain[MAX_SIDE+x]=vec4<f32>(0.);
        terrain[2u*MAX_SIDE+x]=vec4<f32>(0.);
    }
    if x>=cfg.nx{return;}let base=strata_base(x);
    strata[base]=vec2<f32>(0.);strata[base+1u]=vec2<f32>(0.);strata[base+2u]=vec2<f32>(0.);
}
