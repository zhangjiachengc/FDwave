%% Simulation7_acoustic_halton.m
% Batch 2-D acoustic simulations that generate vertical particle velocity
% (Vz) seismograms using a Halton sequence for source locations.
%
% This script is configured for the velocity model stored in
% ``V_3450-3800.mat`` (variable ``V``) and assumes the following modelling
% parameters:
%   * nx = 201 grid points in x (horizontal) direction.
%   * nz = 201 grid points in z (depth) direction.
%   * dx = dz = 2.5 m grid spacing.
%   * dt = 0.0002 s time sampling.
%   * 51 receivers at depth index 2, spaced every four grid nodes from the
%     left edge (surface array).
%
% Each simulation excites a 60 Hz Ricker source wavelet whose activation
% time is randomly perturbed.  A total of 3000 simulations are performed
% and the resulting Vz gathers (nt x 51) are stored in ``Seisdata``.  The
% randomly generated source parameters are saved in the companion MAT file
% ``source_parameters.mat``.
%
% The script uses a simple second-order acoustic solver (pressure-free
% formulation for the vertical particle velocity) with quadratic absorbing
% layers applied through a scalar damping mask.  The implementation focuses
% on clarity and reproducibility rather than extreme performance.

%% Housekeeping
clearvars; close all; clc;

%% User-configurable paths
this_dir = fileparts(mfilename('fullpath'));
model_path = fullfile(this_dir, 'V_3450-3800.mat');
if ~isfile(model_path)
    error('Velocity model not found at %s. Please adjust ''model_path''.', model_path);
end

output_dir = fullfile(this_dir, 'Seisdata');
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

%% Modelling constants
nx = 201;          % number of grid nodes in x
nz = 201;          % number of grid nodes in z
dx = 2.5;          % grid spacing in metres
dz = 2.5;
dt = 2.0e-4;       % time sampling in seconds
nt = 1500;         % number of time steps (0.3 s record length)

% Receiver configuration (surface array one grid node below the free
% surface; indices are 1-based in MATLAB)
receiver_depth = 2;                                     % index along z
receiver_indices = 1 + (0:50) * 4;                      % horizontal indices
n_receivers = numel(receiver_indices);

% Absorbing boundary setup
nab = 20;                                               % absorbing width in grid nodes
alpha_max = 3.0;                                        % maximum damping strength

% Source wavelet properties
num_sources = 3000;
source_frequency = 60;                                  % Hz
activation_jitter = 0.05;                               % seconds (uniform [0, activation_jitter])

% Physical constants
load(model_path, 'V');
vp = V;
if ~isequal(size(vp), [nz, nx])
    error('Unexpected velocity model size. Expected %dx%d nodes.', nz, nx);
end

%% Pre-compute absorbing mask (quadratic taper)
damp = ones(nz, nx);
idx = 1:nx;
id = 1:nz;
% horizontal taper
left = max(0, (nab - (idx - 1)) / nab);
right = max(0, (nab - (nx - idx)) / nab);
h_damp = (left + right) .^ 2;
% vertical taper
top = max(0, (nab - (id - 1)') / nab);
bottom = max(0, (nab - (nz - id)') / nab);
v_damp = (top + bottom) .^ 2;
alpha = alpha_max * (h_damp + v_damp);
damp = exp(-alpha * dt);

%% Prepare source catalogue (Halton sequence for quasi-random uniform sampling)
hs = haltonset(2, 'Skip', 1e3, 'Leap', 37);
hs = scramble(hs, 'RR2');
raw_points = net(hs, num_sources);

% Map Halton points from [0, 1] to the requested physical domain [50, 450] m
source_range = [50, 450];
source_positions_m = source_range(1) + diff(source_range) * raw_points;

% Convert to grid indices (ensure sources stay within interior nodes)
source_indices = zeros(num_sources, 2);
for ii = 1:num_sources
    sx = round(source_positions_m(ii, 1) / dx) + 1;
    sz = round(source_positions_m(ii, 2) / dz) + 1;
    sx = min(max(sx, 1 + nab), nx - nab);
    sz = min(max(sz, 1 + nab), nz - nab);
    source_indices(ii, :) = [sx, sz];
end

% Random activation times for each source
source_times = rand(num_sources, 1) * activation_jitter;

% Persist catalogue for downstream use
source_parameters = struct();
source_parameters.positions_m = source_positions_m;
source_parameters.indices = source_indices;
source_parameters.activation_times = source_times;
source_parameters.frequency = source_frequency;
source_parameters.dx = dx;
source_parameters.dz = dz;
source_parameters.dt = dt;
source_parameters.nt = nt;
source_parameters.receivers = receiver_indices;
save(fullfile(this_dir, 'source_parameters.mat'), '-struct', 'source_parameters');

%% Time stepping buffers (allocated once and re-used per source)
vz_now = zeros(nz, nx);
vz_prev = vz_now;
vz_next = vz_now;

%% Finite-difference coefficients for the Laplacian (second-order central)
inv_dx2 = 1 / (dx ^ 2);
inv_dz2 = 1 / (dz ^ 2);

%% Batch simulations
fprintf('Starting %d acoustic simulations...\n', num_sources);
for ss = 1:num_sources
    sx = source_indices(ss, 1);
    sz = source_indices(ss, 2);

    % Reset fields for the new simulation
    vz_now(:) = 0;
    vz_prev(:) = 0;

    % Source wavelet for this shot
    delay = source_times(ss) + 1.5 / source_frequency;  % ensures wavelet is centred
    wavelet = ricker_wavelet_local(source_frequency, dt, nt, delay);

    % Storage for seismogram (Vz only)
    seis = zeros(nt, n_receivers);

    % Time marching
    for it = 1:nt
        % 2-D Laplacian (interior update only)
        lap = zeros(nz, nx);
        lap(2:end-1, 2:end-1) = ...
            (vz_now(2:end-1, 3:end) - 2 * vz_now(2:end-1, 2:end-1) + vz_now(2:end-1, 1:end-2)) * inv_dx2 + ...
            (vz_now(3:end, 2:end-1) - 2 * vz_now(2:end-1, 2:end-1) + vz_now(1:end-2, 2:end-1)) * inv_dz2;

        % Update equation (second-order in time)
        vz_next = (2 * vz_now - vz_prev) + (dt ^ 2) * ( (vp .^ 2) .* lap );

        % Inject source term at its grid node
        vz_next(sz, sx) = vz_next(sz, sx) + wavelet(it);

        % Apply absorbing boundaries
        vz_next = vz_next .* damp;

        % Record Vz at receiver locations
        seis(it, :) = vz_next(receiver_depth, receiver_indices);

        % Rotate buffers
        vz_prev = vz_now;
        vz_now = vz_next;
    end

    % Save seismogram for this source
    outfile = fullfile(output_dir, sprintf('Seisdata_%04d.mat', ss));
    save(outfile, 'seis');

    if mod(ss, 100) == 0
        fprintf('  Completed %d / %d simulations.\n', ss, num_sources);
    end
end

fprintf('All simulations completed. Output written to %s.\n', output_dir);

%% ------------------------------------------------------------------------
function w = ricker_wavelet_local(f0, dt_local, nt_local, delay)
%RICKER_WAVELET_LOCAL Generate a column vector containing a Ricker wavelet.
t = (0:nt_local-1)' * dt_local;
tau = t - delay;
pf = pi * f0 * tau;
w = (1 - 2 * pf.^2) .* exp(-pf.^2);
end
