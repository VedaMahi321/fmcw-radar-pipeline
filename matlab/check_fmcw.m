function check_fmcw
% Independent base-MATLAB checks of the FMCW TDM-MIMO pipeline (no toolboxes).
c = 299792458; cfg = struct('fc',77e9,'S',30e12,'fs',10e6,'Ns',256,'Nc',64,'tc',60e-6,'Ntx',2,'Nrx',4);
lam = c/cfg.fc; B = cfg.S*cfg.Ns/cfg.fs;
dR = c/(2*B); dv = lam/(2*cfg.Ntx*cfg.Nc*cfg.tc); vmax = lam/(4*cfg.Ntx*cfg.tc);
fprintf('dR %.3f m, Rmax %.1f m, dv %.3f m/s, vmax %.2f m/s\n', dR, cfg.fs*c/(2*cfg.S), dv, vmax);
% single targets
T = [12 -4 0; 30 6 20; 45 0 -25];
for i = 1:3
    p = best_point(cfg, T(i,:), 25, i);
    fprintf('target R %4.1f v %5.1f az %5.1f -> %5.2f %5.2f %5.1f\n', T(i,:), p);
    assert(abs(p(1)-T(i,1)) <= dR && abs(p(2)-T(i,2)) <= dv && abs(p(3)-T(i,3)) <= 6);
end
% TDM motion compensation near vmax
p = best_point(cfg, [25 7 15], 30, 7); assert(abs(p(3) - 15) <= 5);
% velocity above vmax aliases
p = best_point(cfg, [25 12 0], 30, 8); wrapped = mod(12 + vmax, 2*vmax) - vmax;
fprintf('12 m/s reads %.2f (wrapped %.2f)\n', p(2), wrapped); assert(abs(p(2) - wrapped) <= dv);
% two targets 3 range cells apart are resolved
cube = sim_cube(cfg, [20 2 0; 20+3*dR 2 0], 25, 9); rd = rdmap(cube); P = squeeze(sum(abs(rd).^2,1));
[di,ri] = find(cfar(P,1e-5)); fl = median(P(:)); keep = 10*log10(P(sub2ind(size(P),di,ri))/fl) > 20;
rr = sort((ri(keep)-1)*dR); assert(numel(rr) >= 2 && rr(end) - rr(1) > 2*dR);
% CFAR false-alarm rate on noise (approximate: the windows correlate cells)
fa = zeros(10,1);
for s = 1:10, r0 = rdmap(sim_cube(cfg, zeros(0,3), 0, 100+s)); d = cfar(squeeze(abs(r0(1,:,:)).^2),1e-3); fa(s) = mean(d(:)); end
fprintf('CFAR false-alarm rate %.2e (nominal 1e-3)\n', mean(fa)); assert(mean(fa) > 0.5e-3 && mean(fa) < 2e-3);
disp('all FMCW checks passed');
end

function p = best_point(cfg, tgt, snr, seed)
c = 299792458; lam = c/cfg.fc; B = cfg.S*cfg.Ns/cfg.fs; dR = c/(2*B);
dv = lam/(2*cfg.Ntx*cfg.Nc*cfg.tc);
rd = rdmap(sim_cube(cfg, tgt, snr, seed)); P = squeeze(sum(abs(rd).^2,1));
det = cfar(P,1e-5); det(:,1) = false; [di,ri] = find(det);
[~,j] = max(P(sub2ind(size(P),di,ri))); d = di(j); r = ri(j);
f = (d - 1 - cfg.Nc/2)/(cfg.Nc*cfg.Ntx*cfg.tc);
v = rd(:,d,r);
for tx = 0:cfg.Ntx-1
    idx = tx*cfg.Nrx + (1:cfg.Nrx); v(idx) = v(idx)*exp(-2j*pi*f*tx*cfg.tc);
end
n = 64; sp = abs(fftshift(fft(v, n))); [~,k] = max(sp); k = k - 1 - n/2;
p = [(r-1)*dR, (d-1-cfg.Nc/2)*dv, asind(max(min(2*k/n,1),-1))];
end

function cube = sim_cube(cfg, tg, snr, seed)
rng(seed); c = 299792458; lam = c/cfg.fc; n = 0:cfg.Ns-1; m = (0:cfg.Nc-1).'; T = cfg.Ntx*cfg.tc;
nv = cfg.Ntx*cfg.Nrx; cube = zeros(nv, cfg.Nc, cfg.Ns);
for i = 1:size(tg,1)
    a = 10^(snr/20)/sqrt(cfg.Ns*cfg.Nc); fb = 2*cfg.S*tg(i,1)/c; fd = 2*tg(i,2)/lam; st = sind(tg(i,3));
    for tx = 0:cfg.Ntx-1
        for rx = 0:cfg.Nrx-1
            k = tx*cfg.Nrx + rx;
            ph = 2*pi*fb*n/cfg.fs + 2*pi*fd*(m*T + tx*cfg.tc) + pi*k*st;
            cube(k+1,:,:) = squeeze(cube(k+1,:,:)) + a*exp(1j*ph);
        end
    end
end
cube = cube + (randn(size(cube)) + 1j*randn(size(cube)))/sqrt(2);
end

function rd = rdmap(cube)
[~,nc,ns] = size(cube);
wr = reshape(hann_np(ns),1,1,ns); wd = reshape(hann_np(nc),1,nc,1);
x = fft(cube.*wr, [], 3); rd = fftshift(fft(x.*wd, [], 2), 2);
end

function w = hann_np(n)
w = 0.5 - 0.5*cos(2*pi*(0:n-1)/(n-1));
end

function det = cfar(P, pfa)
gd = 2; gr = 2; td = 4; tr = 8;
big = boxsum(P, gd+td, gr+tr); small = boxsum(P, gd, gr);
nb = (2*(gd+td)+1)*(2*(gr+tr)+1); ns = (2*gd+1)*(2*gr+1); nt = nb - ns;
noise = (big - small)/nt; alpha = nt*(pfa^(-1/nt) - 1);
pk = true(size(P));
for i = -1:1, for j = -1:1, pk = pk & P >= circshift(P,[i j]); end, end
det = P > alpha*noise & pk;
end

function s = boxsum(P, hd, hr)
s = zeros(size(P));
for i = -hd:hd, for j = -hr:hr, s = s + circshift(P,[i j]); end, end
end
