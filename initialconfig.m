conf = struct();

% Roboter-Setup
conf.robotModel = 'frankaEmikaPanda';
conf.eeName = 'panda_link8';

% Kiste und Umgebung
conf.kiste.pos = [0.5, 0, 0.165];
conf.kiste.dim = [0.4, 0.3, 0.29];
conf.kiste.grid = [4, 5];
conf.kiste.spacing = 0.075;

conf.wallN.pos = [0.7, 0, 0.165];
conf.wallN.dim = [0.02, 0.3, 0.29];
conf.wallE.pos = [0.5, 0.15, 0.165];
conf.wallE.dim = [0.4, 0.02, 0.29];
conf.wallS.pos = [0.3, 0, 0.165];
conf.wallS.dim = [0.02, 0.3, 0.29];
conf.wallW.pos = [0.5, -0.15, 0.165];
conf.wallW.dim = [0.4, 0.02, 0.29];

conf.kiste.slots = cell(conf.kiste.grid(1), conf.kiste.grid(2));

% Zielbereiche
conf.targets.names = {'NRW', 'Buegelflasche', 'Langhals', 'Euro', 'Steinie'};
conf.targets.radius = 0.6;
conf.targets.angles = linspace(pi/4, 3*pi/4, 5);
conf.targets.pos = [];
conf.targets.slotsPerZone = [2, 2];
conf.targets.slotSpacing = 0.08;
conf.targets.occupancy = zeros(5, 4);

% Mundstücke
CC = 1;
LM = 2;

% Flaschen [Höhe, Mundstück, Durchmesser, Gewicht_leer, Gewicht_voll]
conf.bottle.Langhals = [0.27, CC, 0.0685, 0.4, 0.9];
conf.bottle.NRW = [0.26, CC, 0.0675, 0.36, 0.86];
conf.bottle.Steinie = [0.255, CC, 0.0691, 0.31, 0.81];
conf.bottle.Buegelflasche = [0.255, LM, 0.0597, 0.39, 0.89];
conf.bottle.Euro = [0.228, CC, 0.0705, 0.37, 0.87];

conf.bottleTypes = fieldnames(conf.bottle);

% Sicherheits- & Regelparamter
conf.safety.maxForce = 20;
conf.safety.liftHeight = 0.2;
conf.safety.hoverHeight = 0.15; % 15cm über Flasche
conf.safety.bounds.x = [-5, 5];
conf.safety.bounds.y = [-5, 5];
conf.safety.bounds.z = [0.0, 3.0];

% Thresholds
conf.physics.forceThreshold = 0.01; %0.01 N