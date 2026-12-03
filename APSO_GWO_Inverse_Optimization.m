%% Hybrid APSO-GWO Algorithm for Variable-Step Heating Profile

clear; clc; close all;
rng(1,'twister');

fprintf('\n=== Hybrid APSO-GWO Heating Profile Optimization ===\n');
tic;

%% 1. User-Defined Parameters
T_start_C     = 72;             
T_target_C    = 95;             
maxRampRate   = 8;              
T_total       = 20;             
maxPeltierT_C = 105;            

%% 2. Geometry & Mesh Generation
th_paste   = 0;          
th_pc_bot  = 250e-6;     
th_fluid   = 1.00e-3;    
th_pc_top  = 2e-3;       
L_total    = th_paste + th_pc_bot + th_fluid + th_pc_top;

Nx = 1000;               
dx = L_total / (Nx - 1);
x  = linspace(0, L_total, Nx)';

layer = ones(Nx,1);
layer(x > th_paste)                        = 2;
layer(x > th_paste + th_pc_bot)            = 3;
layer(x > th_paste + th_pc_bot + th_fluid) = 4;

mat(1).rho_cp = [2500, 1000];   
mat(2).rho_cp = [1280, 1350];   
mat(3).rho_cp = [1020, 4250];   
mat(4).rho_cp = mat(2).rho_cp;  
k_vals = [0.70; 5.00; 0.65; 5.00]; 

rho = zeros(Nx,1); cp = zeros(Nx,1); k = zeros(Nx,1);
for i = 1:Nx
    rho(i) = mat(layer(i)).rho_cp(1);
    cp(i)  = mat(layer(i)).rho_cp(2);
    k(i)   = k_vals(layer(i));
end

%% 3. Time Discretization & Setup
dt   = 0.02;               
time = (0:dt:T_total)';
Nt   = numel(time);

fluid_nodes  = find(layer == 3);
x_top_fluid  = x(fluid_nodes(end));
x_sample_pos = x_top_fluid - 0.59e-3; 
[~, idx_sample] = min(abs(x - x_sample_pos));

h           = 25;                        
T_start     = 273.15 + T_start_C;        
T_target    = 273.15 + T_target_C;       
maxPeltierT = 273.15 + maxPeltierT_C;    

% BTCS Matrix Construction
A = spalloc(Nx, Nx, 3*Nx);
for i = 2:Nx-1
    r1 = k(i-1)/dx; r2 = k(i)/dx;
    A(i,i-1) = r1;
    A(i,i  ) = -(r1 + r2 + rho(i)*cp(i)*dx/dt);
    A(i,i+1) = r2;
end
A(1,1) = 1; A(Nx,Nx-1) = k(Nx)/dx; A(Nx,Nx) = -(k(Nx)/dx + h);       
decA = decomposition(A,'lu');

%% 4. Hybrid Algorithm Configuration
maxPossibleSteps = 7;        
minPossibleSteps = 3;        
nVar = maxPossibleSteps*2 + 1; 

% Bounds
tempMin = T_target_C; tempMax = maxPeltierT_C;
holdMin = 0.5;        holdMax = 10;

VarMin = [repmat(tempMin,1,maxPossibleSteps) repmat(holdMin,1,maxPossibleSteps) minPossibleSteps];
VarMax = [repmat(tempMax,1,maxPossibleSteps) repmat(holdMax,1,maxPossibleSteps) maxPossibleSteps];

% Hybrid Parameters
nPop    = 150;   % Population size
maxIt   = 100;    % Iterations
wMax    = 0.9; wMin = 0.4;  % PSO Inertia
c1      = 1.5;   % PSO Cognitive (Personal Learning)
c2      = 1.5;   % PSO Social (Global Learning - modified for GWO)

% Stability check indices (t > 7s)
idx_stability = find(time > 7.0); 

params = struct('dx',dx,'dt',dt,'Nt',Nt,'time',time,'idx_sample',idx_sample,...
    'decA',decA,'h',h,'T_start',T_start,'T_target',T_target,'rho',rho,'cp',cp,...
    'k',k,'Nx',Nx,'idx_stability',idx_stability,'rampRate',maxRampRate,...
    'maxPeltierT',maxPeltierT,'minSteps',minPossibleSteps,'maxSteps',maxPossibleSteps,...
    'T_total',T_total);

%% 5. Initialization
% Initialize Particles (PSO components)
particle = repmat(struct('pos',[],'vel',[],'cost',[],'bestPos',[],'bestCost',[]), nPop, 1);

% Initialize Wolves (GWO components)
Alpha_pos = zeros(1,nVar); Alpha_score = inf;
Beta_pos  = zeros(1,nVar); Beta_score  = inf;
Delta_pos = zeros(1,nVar); Delta_score = inf;

% Max velocity for clamping
vMax = 0.1 * (VarMax - VarMin);
vMin = -vMax;

fprintf('Initializing Hybrid Population...\n');
for i=1:nPop
    % Random Initialization
    numSteps = randi([minPossibleSteps, maxPossibleSteps]);
    posTemps = sort(tempMin + rand(1,maxPossibleSteps)*(tempMax - tempMin),'descend');
    posHolds = holdMin + rand(1,maxPossibleSteps)*(holdMax - holdMin);
    
    particle(i).pos = [posTemps posHolds numSteps];
    particle(i).vel = zeros(1,nVar);
    
    % Evaluate
    particle(i).cost = costFunctionHybrid(particle(i).pos, params);
    particle(i).bestPos  = particle(i).pos;
    particle(i).bestCost = particle(i).cost;
    
    % Update GWO Leaders
    if particle(i).cost < Alpha_score
        Alpha_score = particle(i).cost; Alpha_pos = particle(i).pos;
    elseif particle(i).cost < Beta_score
        Beta_score = particle(i).cost; Beta_pos = particle(i).pos;
    elseif particle(i).cost < Delta_score
        Delta_score = particle(i).cost; Delta_pos = particle(i).pos;
    end
end

%% 6. Main Hybrid Loop
for it=1:maxIt
    % Update Adaptive Parameters
    w = wMax - (wMax-wMin)*(it/maxIt); % PSO Inertia decay
    a = 2 - it * ((2)/maxIt);          % GWO Linear decay parameter
    
    for i=1:nPop
        % --- GWO COMPONENT: Calculate Guided Direction ---
        % Calculates where the particle "should" go based on Alpha, Beta, Delta
        r1 = rand(1,nVar); r2 = rand(1,nVar);
        
        A1 = 2*a*r1 - a; C1 = 2*r2;
        D_alpha = abs(C1.*Alpha_pos - particle(i).pos);
        X1 = Alpha_pos - A1.*D_alpha;
        
        r1 = rand(1,nVar); r2 = rand(1,nVar);
        A2 = 2*a*r1 - a; C2 = 2*r2;
        D_beta = abs(C2.*Beta_pos - particle(i).pos);
        X2 = Beta_pos - A2.*D_beta;
        
        r1 = rand(1,nVar); r2 = rand(1,nVar);
        A3 = 2*a*r1 - a; C3 = 2*r2;
        D_delta = abs(C3.*Delta_pos - particle(i).pos);
        X3 = Delta_pos - A3.*D_delta;
        
        % The GWO suggested position for this particle
        X_GWO = (X1 + X2 + X3) / 3;
        
        % --- PSO COMPONENT: Velocity Update ---
        % Instead of pulling towards a single global best, we pull towards 
        % the GWO consensus (X_GWO).
        r_pso1 = rand(1,nVar);
        r_pso2 = rand(1,nVar);
        
        particle(i).vel = w * particle(i).vel ...
            + c1 * r_pso1 .* (particle(i).bestPos - particle(i).pos) ...
            + c2 * r_pso2 .* (X_GWO - particle(i).pos);
        
        % Velocity Clamping
        particle(i).vel = max(min(particle(i).vel, vMax), vMin);
        
        % Position Update
        particle(i).pos = particle(i).pos + particle(i).vel;
        
        % --- BOUNDARY & CONSTRAINT HANDLING ---
        % 1. Check hard bounds
        particle(i).pos = max(min(particle(i).pos, VarMax), VarMin);
        
        % 2. Integer Steps
        particle(i).pos(end) = round(particle(i).pos(end));
        currentSteps = particle(i).pos(end);
        
        % 3. Sort Temperatures (Physics constraint: Step-down heating)
        % Only sort the active temperatures
        particle(i).pos(1:currentSteps) = sort(particle(i).pos(1:currentSteps), 'descend');
        
        % --- EVALUATION ---
        particle(i).cost = costFunctionHybrid(particle(i).pos, params);
        
        % Update Personal Best (PSO Memory)
        if particle(i).cost < particle(i).bestCost
            particle(i).bestCost = particle(i).cost;
            particle(i).bestPos  = particle(i).pos;
        end
        
        % Update GWO Leaders (Social Hierarchy)
        if particle(i).cost < Alpha_score
            Alpha_score = particle(i).cost; Alpha_pos = particle(i).pos;
        elseif particle(i).cost > Alpha_score && particle(i).cost < Beta_score
            Beta_score = particle(i).cost; Beta_pos = particle(i).pos;
        elseif particle(i).cost > Beta_score && particle(i).cost < Delta_score
            Delta_score = particle(i).cost; Delta_pos = particle(i).pos;
        end
    end
    
    fprintf('Iter %3d | Best Cost=%.4f | Steps=%d | Temp(1)=%.2f°C\n',...
        it, Alpha_score, round(Alpha_pos(end)), Alpha_pos(1));
end

%% 7. Results Visualization
opt = Alpha_pos;
numOptSteps = round(opt(end));
finalTemps = opt(1:numOptSteps);
finalHolds = opt(maxPossibleSteps+1 : maxPossibleSteps+numOptSteps);

fprintf('\n==================================================\n');
fprintf('        HYBRID APSO-GWO OPTIMAL PROFILE\n');
fprintf('==================================================\n');
fprintf(' Total Steps: %d\n', numOptSteps);
fprintf('--------------------------------------------------\n');
fprintf('| Step | Temperature [°C] |  Hold Time [s]   |\n');
fprintf('--------------------------------------------------\n');
for s = 1:numOptSteps
    fprintf('|  %d   |     %7.2f      |      %6.2f      |\n', s, finalTemps(s), finalHolds(s));
end
fprintf('--------------------------------------------------\n');

% Simulate & Plot
Tb_opt = generateProfileAdaptive(opt, params);
Trec   = solveBTCS(Tb_opt, params);
Trec_C = Trec - 273.15;

% Calculate final metrics
err_stable = Trec_C(idx_stability) - T_target_C;
max_overshoot = max(0, max(Trec_C - T_target_C));
max_undershoot = abs(min(0, min(err_stable))); % Dip in stable zone

fprintf('\nMetrics:\n');
fprintf('Max Overshoot:  %.3f °C\n', max_overshoot);
fprintf('Max Undershoot: %.3f °C (in stable zone)\n', max_undershoot);
fprintf('Optimization Time: %.2f s\n', toc);

figure('Color','w');
plot(time, Tb_opt-273.15, 'r', 'LineWidth', 2); hold on;
plot(time, Trec-273.15, 'b', 'LineWidth', 2);
yline(T_target_C, 'k--', 'Target', 'LineWidth', 1.5);
xline(7.0, 'g:', 'Stability Start');
xlabel('Time [s]'); ylabel('Temperature [°C]');
title(['Hybrid APSO-GWO Result (' num2str(numOptSteps) ' Steps)']);
legend('Heater Profile', 'Sample Temp', 'Target', 'Stability Zone');
grid on;

%% --- HELPER FUNCTIONS ---

function E = costFunctionHybrid(x, p)
    numSteps = round(x(end));
    temps = x(1:numSteps);
    holds = x(p.maxSteps+1:p.maxSteps+numSteps);
    
    % Hard Penalties
    if any(diff(temps) > 0), E = 1e6; return; end % Not descending
    if any(temps > (p.maxPeltierT - 273.15)), E = 1e6; return; end
    
    % Physics Simulation
    Tb = generateProfileAdaptive(x, p);
    Tre = solveBTCS(Tb, p);
    
    % Error Calculation
    error_curve = Tre - p.T_target;
    
    % 1. Stability Accuracy (MAE in stable zone)
    stable_errs = error_curve(p.idx_stability);
    mae_stable  = mean(abs(stable_errs));
    
    % 2. Dip Penalty (Penalize undershoot heavily)
    % We want error to be >= 0 mostly, or close to 0.
    max_dip = max(0, -min(stable_errs)); 
    
    % 3. Overshoot Penalty
    overshoot = max(0, max(error_curve));
    
    % 4. Time Penalty (Minimize total profile duration slightly)
    physTime = sum(holds) + sum(abs(temps - [p.T_start-273.15, temps(1:end-1)])/p.rampRate);
    
    % Weighted Cost
    % Heavy penalty on Dips (max_dip) to prevent cooling below target
    E = 2.0*mae_stable + 3.0*max_dip + 0.8*overshoot + 0.1*(physTime/p.T_total);
end

function Tb = generateProfileAdaptive(x, p)
    numSteps = round(x(end));
    tempsC = x(1:numSteps);
    holds  = x(p.maxSteps+1:p.maxSteps+numSteps);
    tempsK = tempsC + 273.15;
    
    Tb = zeros(p.Nt, 1);
    idx = 1;
    currentT = p.T_start;
    
    for s = 1:numSteps
        % Ramp
        tRamp = abs(tempsK(s) - currentT) / p.rampRate;
        rampSteps = round(tRamp / p.dt);
        stepsToFill = min(rampSteps, p.Nt - idx);
        for i = 1:stepsToFill
             Tb(idx) = currentT + sign(tempsK(s)-currentT) * p.rampRate * i * p.dt;
             idx = idx + 1;
        end
        currentT = tempsK(s);
        
        % Hold
        holdSteps = round(holds(s) / p.dt);
        stepsToFill = min(holdSteps, p.Nt - idx);
        if stepsToFill > 0
            Tb(idx : idx+stepsToFill-1) = tempsK(s);
            idx = idx + stepsToFill;
        end
    end
    
    if idx <= p.Nt
        Tb(idx:end) = tempsK(end);
    end
end

function Tre = solveBTCS(Tb, p)
    Tfld = p.T_start * ones(p.Nx, 1);
    Tre = zeros(p.Nt, 1);
    coeff = -p.rho(2:p.Nx-1) .* p.cp(2:p.Nx-1) * p.dx / p.dt;
    
    % Pre-calculate parts of RHS
    % A is constant, decomposed once in main struct (p.decA)
    
    for ti = 1:p.Nt
        rhs = zeros(p.Nx, 1);
        rhs(2:p.Nx-1) = coeff .* Tfld(2:p.Nx-1);
        rhs(1) = Tb(ti);
        rhs(p.Nx) = -p.h * p.T_start;
        
        Tfld = p.decA \ rhs;
        Tre(ti) = Tfld(p.idx_sample);
    end
end
