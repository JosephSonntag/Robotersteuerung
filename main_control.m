clear; clc; close all;
initialconfig;

%% Initialisierung
% Roboter und IK
robot = loadrobot(conf.robotModel, 'DataFormat', 'column');
ik = inverseKinematics('RigidBodyTree', robot);
weights = [0.1, 0.1, 0.1, 1, 1, 1];

%% Test init
warnState = warning("off", "robotics:robotmanip:urdfimporter:IntertialComponentsMissing");
cleanup = onCleanup(@()warning(warnState));

% Greifer-Finger fixieren
robot.Bodies{10}.Joint.HomePosition = 0.04;
robot.Bodies{11}.Joint.HomePosition = 0.04;
robot.Bodies{10}.Joint.PositionLimits = [0.0, 0.05];
robot.Bodies{11}.Joint.PositionLimits = [0.0, 0.05];

% 9. Glied Kollision optimieren
[isColliding, sepdist, ~] = checkCollision(robot, homeConfiguration(robot), "Exhaustive", "on");
[r, c] = find(isnan(sepdist));


clearCollision(robot.Bodies{9});
clearCollision(robot.Bodies{10});
clearCollision(robot.Bodies{11});
addCollision(robot.Bodies{9}, "cylinder", [0.07, 0.05], trvec2tform([0.0, 0, 0.025]));

%%


% Workspace-Grenzen
checkBounds = @(pos) (pos(1) >= conf.safety.bounds.x(1) && pos(1) <= conf.safety.bounds.x(2) && ...
                      pos(2) >= conf.safety.bounds.y(1) && pos(2) <= conf.safety.bounds.y(2) && ...
                      pos(3) >= conf.safety.bounds.z(1) && pos(3) <= conf.safety.bounds.z(2));

% Ganzkörper-Workspace Check
isValidConfig = @(robotModel, config) true;

function [valid, bodyName] = checkAllBodies(robot, config, conf)
    valid = true;
    bodyName = '';
    % Liste aller Körper
    for i = 1:numel(robot.BodyNames)
        % Pos für Körper berechnen
        bodyTform = getTransform(robot, config, robot.BodyNames{i});
        bodyPos = tform2trvec(bodyTform);

        % Check gegen Grenzen aus Config
        if bodyPos(1) < conf.safety.bounds.x(1) || bodyPos(1) > conf.safety.bounds.x(2) || ...
           bodyPos(2) < conf.safety.bounds.y(1) || bodyPos(2) > conf.safety.bounds.y(2) || ...
           bodyPos(3) < conf.safety.bounds.z(1) || bodyPos(3) > conf.safety.bounds.z(2)

            valid = false;
            bodyName = robot.BodyNames{i};
            return;
        end
    end
end


% Startposition Roboter einstellen
initialConfig = homeConfiguration(robot);
initialTargetPos = trvec2tform([0, 0.3, 0.585]) * axang2tform([0 1 0 pi]);
[cfgHome, ~] = ik(conf.eeName, initialTargetPos, weights, initialConfig);
previousConfig = cfgHome;

figure('Name', 'Franka Simulation Workspace');
show(robot, cfgHome, 'Frames', 'off');
hold on;
view(3);
axis equal;
grid on;

% Kiste
wallNobj = collisionBox(conf.wallN.dim(1), conf.wallN.dim(2), conf.wallN.dim(3));
wallNobj.Pose = trvec2tform(conf.wallN.pos);
[~, pwallN] = show(wallNobj);
pwallN.FaceColor = [0.2 0.2 0.2];
pwallN.FaceAlpha = 0.5;

wallEobj = collisionBox(conf.wallE.dim(1), conf.wallE.dim(2), conf.wallE.dim(3));
wallEobj.Pose = trvec2tform(conf.wallE.pos);
[~, pwallE] = show(wallEobj);
pwallE.FaceColor = [0.2 0.2 0.2];
pwallE.FaceAlpha = 0.5;

wallSobj = collisionBox(conf.wallS.dim(1), conf.wallS.dim(2), conf.wallS.dim(3));
wallSobj.Pose = trvec2tform(conf.wallS.pos);
[~, pwallS] = show(wallSobj);
pwallS.FaceColor = [0.2 0.2 0.2];
pwallS.FaceAlpha = 0.5;

wallWobj = collisionBox(conf.wallW.dim(1), conf.wallW.dim(2), conf.wallW.dim(3));
wallWobj.Pose = trvec2tform(conf.wallW.pos);
[~, pwallW] = show(wallWobj);
pwallW.FaceColor = [0.2 0.2 0.2];
pwallW.FaceAlpha = 0.5;

% Zielbereiche
for i = 1:length(conf.targets.names)
    pos = [conf.targets.radius*cos(conf.targets.angles(i)), ...
           conf.targets.radius*sin(conf.targets.angles(i)), 0.02];
    target = collisionCylinder(0.1, 0.01);
    target.Pose =trvec2tform(pos);
    [~, p] = show(target);
    p.FaceColor = 'green';
    text(pos(1), pos(2), 0.1, conf.targets.names{i});
    targetsingle{i} = target;
end

% Flaschen
rng('shuffle'); %flaschen zufaellig initialisieren
for r = 1:conf.kiste.grid(1)
    for c = 1:conf.kiste.grid(2)
        % zufälligen Typ wählen
        idx = randi(length(conf.bottleTypes));
        typeName = conf.bottleTypes{idx};

        % zufällig ob voll/leer
        istVoll = randi([0, 1]);

        % Daten in Kiste speichern
        conf.kiste.slots{r, c} = struct( ...
            'Typ', typeName, ...
            'Specs', conf.bottle.(typeName), ...
            'isFull', istVoll);
    end
end

% Safety Environment erstellen
env = {wallNobj, wallEobj, wallSobj, wallWobj, targetsingle{1}, targetsingle{2}, targetsingle{3}, targetsingle{4}, targetsingle{5}};

% Planner-Funktion
function [qTraj, success] = planSafePath(robot, env, startConfig, goalConfig)
    % planSafePath: Erstellt eine kollisionsfreie Trajektorie mittels RRT
    
    % 1. Planer-Setup
    planner = manipulatorRRT(robot, env);
    planner.SkippedSelfCollisions = 'parent';
    planner.MaxConnectionDistance = 0.5; % Maximale Distanz zwischen Knoten [cite: 33]
    planner.ValidationDistance = 0.05;    % Auflösung der Kollisionsprüfung [cite: 33]

    isStartOk = checkCollision(robot, startConfig(:), env, 'IgnoreSelfCollision','on', 'SkippedSelfCollisions','parent');
    isGoalOk = checkCollision(robot, goalConfig(:), env, 'IgnoreSelfCollision','on', 'SkippedSelfCollisions','parent');
    fprintf('Start Valid: %d | Goal valid: %d\n', isStartOk, isGoalOk);
    
    s = startConfig(:)';
    g = goalConfig(:)';

    % Reproduzierbarkeit sicherstellen
    rng('default');
    
    % 2. Pfadplanung
    try
        planned_path = plan(planner, s, g);
        shortened_path = shorten(planner, planned_path,20);

        % 3. Pfad glätten/interpolieren
        % Erzeugt gleichmäßige Zwischenschritte für die Animation
        qTraj = interpolate(planner, shortened_path); % [cite: 33]
        success = true;
        fprintf('RRT Pfad gefunden');
    catch
        warning('RRT konnte keinen Pfad finden.');
        
        points = [startConfig(:)'; goalConfig(:)'];
        steps = 50;
        tValues = linspace(0, 1, steps);
        qTraj = interp1([0 1], points, tValues);
        success = true;
    end
end

function qCorrected = fixJointLimits(robot, q)
    qCorrected = q(:);
    for i = 1:9
        lims = robot.Bodies{i}.Joint.PositionLimits;
        % Kleiner Puffer von 1e-4, um numerische Grenzfälle zu vermeiden
        qCorrected(i) = max(lims(1) + 1e-4, min(lims(2) - 1e-4, qCorrected(i)));
    end
end
%% Ausgabe der Flaschenposition
fprintf('Kasten wurde mit %d zufälligen Flaschen befüllt.\n', conf.kiste.grid(1) * conf.kiste.grid(2));
fprintf('Belegung der Mischkiste: \n');
fprintf('%-5s | %-15s | %-10s | %-20s\n', 'Slot', 'Typ', 'Status', 'Position (X, Y, Z)');
fprintf('----------------------------------------------------------------------\n');

% Startpunkt berechnen (Ecke der Kiste)
startX = conf.kiste.pos(1) - (conf.kiste.grid(2)-1)*conf.kiste.spacing/2;
startY = conf.kiste.pos(2) - (conf.kiste.grid(1)-1)*conf.kiste.spacing/2;

for r = 1:conf.kiste.grid(1)
    for c = 1:conf.kiste.grid(2)
        % Daten aus dem Slot holen
        b = conf.kiste.slots{r,c};
        
        % Weltkoordinaten berechnen 
        posX = startX + (c-1)*conf.kiste.spacing;
        posY = startY + (r-1)*conf.kiste.spacing;
        posZ = conf.kiste.pos(3); % Bodenhöhe der Kiste
        
        % Status-Text festlegen [cite: 12, 28]
        status = 'leer';
        if b.isFull, status = 'voll'; end
        
        % Ausgabe in der Konsole
        slotID = sprintf('R%d,C%d', r, c);
        fprintf('%-5s | %-15s | %-10s | (%.3f, %.3f, %.3f)\n', ...
            slotID, b.Typ, status, posX, posY, posZ);
    end
end
fprintf('----------------------------------------------------------------------\n\n');

%% Master Schleife
for r = 1:conf.kiste.grid(1)
    for c = 1:conf.kiste.grid(2)
%c = 2;
%r = 3;

fprintf('\n Berarbeite Flasche an Position R%d, C%d \n', r, c);

targetBottle = conf.kiste.slots{r,c};

%% 1. Anfahren
% Ecke der Kiste
startX = conf.kiste.pos(1) - (conf.kiste.grid(1) - 1) * conf.kiste.spacing/2;
startY = conf.kiste.pos(2) - (conf.kiste.grid(2) - 1) * conf.kiste.spacing/2;

% startposition pro Flasche
x = startX + (c-1) * conf.kiste.spacing;
y = startY + (r-1) * conf.kiste.spacing;
z_hover = conf.kiste.pos(3) + conf.safety.hoverHeight + 0.1;

targetPos = trvec2tform([x, y, z_hover]) * axang2tform([0 1 0 pi]);

% Singularität
%[configHover, solInfo] = ik(conf.eeName, targetPos, weights, previousConfig);
[cfgHover, ~] = ik(conf.eeName, targetPos, weights, cfgHome);


[qTrajRRT, success] = planSafePath(robot, env, cfgHome, cfgHover);
if success
    for i = 1:size(qTrajRRT, 1)
        currentQ = qTrajRRT(i,:);
        show(robot, currentQ', 'PreservePlot', false, 'Visuals','on', 'Collisions','off'); 
        drawnow limitrate;
    end
    previousConfig = qTrajRRT(end, :);
end

%% 2. Höhe bestimmen
fprintf('Starte Tastfahrt zur Höhenmessung (R%d, C%d). \n', r, c);

% Parameter für Tastfahrt
v_approach = 0.01;
f_threshold = conf.physics.forceThreshold;
contactDetected = false;
currentScanPos = targetPos;

% Sicherheitsgrenze (Distanz)
searchDistance = conf.safety.hoverHeight + 0.15;
numSteps = 50;
dz = searchDistance / numSteps;

previousConfig = previousConfig';

for s = 1:numSteps
    currentScanPos(3,4) = currentScanPos(3,4) - dz;

    % Singularität
    [configScan, ~] = ik(conf.eeName, currentScanPos, weights, previousConfig);
    
    % Kraft simulieren
    realBottleTop = conf.kiste.pos(3) + targetBottle.Specs(1);

    if currentScanPos(3,4) <= realBottleTop
        contactDetected = true;
        measuredHeight = currentScanPos(3,4) - conf.kiste.pos(3);
        fprintf('Kontakt! Gemessene Flaschenhöhe: %.3f m (Soll: %.4f m)\n', measuredHeight, targetBottle.Specs(1));
        break;
    end

    % Simulation
    show(robot, configScan, 'PreservePlot', false, 'Frames', 'off');
    drawnow limitrate;
    previousConfig = configScan;
end

if ~contactDetected
    warning('Kein Bodenkontakt innerhalb des Suchbereichs gefunden!');
end

% Zurück auf Hoverpos
fprintf('Fahre zurück auf Sicherheitsabstand. \n');
qReturn = quinticpolytraj([configScan, cfgHover], [0 1], 0:0.1:1);
for i = 1:size(qReturn,2)
    [valid, offendingBody] = checkAllBodies(robot, qReturn(:,i), conf);

    if ~valid
        error('SICHERHEITS-STOPP: Körper "%s" hat die Grenze überschritten!', offendingBody);
    end

    show(robot, qReturn(:,i), 'PreservePlot', false);
    drawnow limitrate;
end

%% 3. Greifen und Flasche bestimmen
fprintf('Starte Greifvorgang (R%d, C%d). \n', r, c);

% Greifer öffnen
fprintf('Greifer wird geöffnet.\n');

graspZ = conf.kiste.pos(3) + measuredHeight - 0.03;
graspPos = trvec2tform([x, y, graspZ]) * axang2tform([0 1 0 pi]);

% Singularität
[configGrasp, ~] = ik(conf.eeName, graspPos, weights, previousConfig);

% Bewegung zur Greifposition
qToGrasp = quinticpolytraj([previousConfig, configGrasp], [0 1], 0:0.1:1);
for i = 1:size(qToGrasp,2)
    [valid, offendingBody] = checkAllBodies(robot, qToGrasp(:,i), conf);

    if ~valid
        error('SICHERHEITS-STOPP: Körper "%s" hat die Grenze überschritten!', offendingBody);
    end

    show(robot, qToGrasp(:,i), 'PreservePlot', false); 
    drawnow;
end
previousConfig = configGrasp;

% Greifer schließen
fprintf('Greifer schließt mit definierter Kraft für Glasflaschen.\n');

% Heben & Gewicht messen
liftZ = graspZ + 0.05;
liftPos = trvec2tform([x, y, liftZ]) * axang2tform([0 1 0 pi]);
[configLift, ~] = ik(conf.eeName, liftPos, weights, configGrasp);

% Gewichtsmessung
measuredMass = targetBottle.isFull * targetBottle.Specs(5) + (1 - targetBottle.isFull) * targetBottle.Specs(4);

isFullDetected = (measuredMass > 0.6); %Schwellenwert für Voll

% Typ-Bestimmung
identifiedType = 'Unbekannt';

if isFullDetected
    fprintf('Status: Flasche ist VOLL (%.2f kg).\n', measuredMass);
    if measuredMass > 0.895
        identifiedType = 'Langhals';
    elseif (0.88 < measuredMass) && (measuredMass <= 0.895)
        identifiedType = 'Buegelflasche';
    elseif (0.865 < measuredMass) && (measuredMass <= 0.88)
        identifiedType = 'Euro';
    elseif (0.835 < measuredMass) && (measuredMass <= 0.865)
        identifiedType = 'NRW'
    elseif measuredMass <= 0.835
        identifiedType = 'Steinie';
    end
else
    fprintf('Status: Flasche ist LEER (%.2f kg).\n', measuredMass);
    if measuredMass > 0.395
        identifiedType = 'Langhals';
    elseif (0.38 < measuredMass) && (measuredMass <= 0.395)
        identifiedType = 'Buegelflasche';
    elseif (0.365 < measuredMass) && (measuredMass <= 0.38)
        identifiedType = 'Euro';
    elseif (0.335 < measuredMass) && (measuredMass <= 0.365)
        identidiedType = 'NRW';
    elseif measuredMass <= 0.335
        identifiedType = 'Steinie';
    end
end

if strcmp(identifiedType, targetBottle.Typ)
    fprintf('Abgleich erfolgreich: Typ %s erkannt.\n', identifiedType);
else
    fprintf('Falsch gemessen: Typ %s erkannt, obwohl es Typ %s ist.\n', identifiedType, targetBottle.Typ);
end

currentPayload = measuredMass;

%% 4. Fahren
fprintf('Transportiere %s zur Zone. \n', identifiedType);

% Ziel-Zone bestimmen
zoneIdx = find(strcmp(conf.targets.names, identifiedType));
if isempty(zoneIdx) 
    zoneIdx = 5; 
end

% Freien Slot finden
currentOccupancy = find(conf.targets.occupancy(zoneIdx, :) == 0, 1);
if isempty(currentOccupancy)
    error('Zielzone %s ist voll!', conf.targets.names{zoneIdx});
end

% Ablagekoordinaten berechenn
zoneCenter = [conf.targets.radius * cos(conf.targets.angles(zoneIdx)), ...
              conf.targets.radius * sin(conf.targets.angles(zoneIdx))];

% Versatz in Zone (Grid)
[r_slot, c_slot] = ind2sub(conf.targets.slotsPerZone, currentOccupancy);
offsetX = (c_slot - 1.5) * conf.targets.slotSpacing;
offsetY = (r_slot - 1.5) * conf.targets.slotSpacing;

% Finale Absetz-Position // Flaschenhöhe beachten
placePos = [zoneCenter(1) + offsetX, zoneCenter(2) + offsetY, conf.kiste.pos(3) + 0.05];

% Mindesthöhe berechnen
maxBottleHeight = 0.27;
z_travel = conf.kiste.pos(3) + maxBottleHeight + conf.safety.hoverHeight;
hubX = 0; %mean(conf.safety.bounds.x);
hubY = 0.3; %mean(conf.safety.bounds.y);

% Bahnplanung mit Waypoints und Trajektorie
% waypointPos = [mean(hubX, hubY, z_travel];

T_lift = trvec2tform([x, y, z_travel]) * axang2tform([0 1 0 pi]);
T_hub = trvec2tform([hubX, hubY, z_travel]) * axang2tform([0 1 0 pi]);
T_overTarget = trvec2tform([placePos(1), placePos(2), z_travel]) * axang2tform([0 1 0 pi]);
T_dropHover = trvec2tform([placePos(1), placePos(2), placePos(3) + 0.1]) * axang2tform([0 1 0 pi]);

[cfgLift, ~] = ik(conf.eeName, T_lift, weights, previousConfig);
[cfgHub, ~] = ik(conf.eeName, T_hub, weights, cfgLift);
[cfgOverTarget, ~] = ik(conf.eeName, T_overTarget, weights, cfgHub);
[cfgDropHover, ~] = ik(conf.eeName, T_dropHover, weights, cfgOverTarget);

cfgLift = fixJointLimits(robot, cfgLift);
cfgHub = fixJointLimits(robot, cfgHub);
cfgOverTarget = fixJointLimits(robot, cfgOverTarget);
cfgDropHover = fixJointLimits(robot, cfgDropHover);


%%
[qTrajRRT, success] = planSafePath(robot, env, previousConfig, cfgLift);
if success
    for i = 1:size(qTrajRRT, 1)
        currentQ = qTrajRRT(i,:);
        show(robot, currentQ', 'PreservePlot', false, 'Visuals','on', 'Collisions','off'); 
        drawnow limitrate;
    end
    previousConfig = qTrajRRT(end, :);
end
[qTrajRRT, success] = planSafePath(robot, env, cfgLift, cfgHub);
if success
    for i = 1:size(qTrajRRT, 1)
        currentQ = qTrajRRT(i,:);
        %    error('SICHERHEITS-STOPP: Körper "%s" hat die Grenze überschritten!', offendingBody);
        %end
        show(robot, currentQ', 'PreservePlot', false, 'Visuals','on', 'Collisions','off'); 
        drawnow limitrate;
    end
    previousConfig = qTrajRRT(end, :);
end
[qTrajRRT, success] = planSafePath(robot, env, cfgHub, cfgOverTarget);
if success
    for i = 1:size(qTrajRRT, 1)
        currentQ = qTrajRRT(i,:);
        show(robot, currentQ', 'PreservePlot', false); 
        drawnow limitrate;
    end
    previousConfig = qTrajRRT(end, :);
end
[qTrajRRT, success] = planSafePath(robot, env, cfgOverTarget, cfgDropHover);
currentZ = 0;
if success
    for i = 1:size(qTrajRRT, 1)
        currentQ = qTrajRRT(i,:);
        show(robot, currentQ', 'PreservePlot', false); 
        drawnow limitrate;
    end
    finalConfig = qTrajRRT(end, :);
    previousConfig = finalConfig;
    currentEETransform = getTransform(robot, finalConfig', conf.eeName);
    currentZ = currentEETransform(3, 4);
    fprintf('Höhe gerade: %.4f m\n', currentZ);
end



%% 5. Abstellen via Kraftregelung

fprintf('Setze Flache vorsichtig ab. \n');
v_approach = 0.01;
f_threshold = conf.physics.forceThreshold;
contactDetected = false;
currentDropPos = T_dropHover;

searchDistance = conf.safety.hoverHeight + 0.15;
numSteps = 50;
dz = searchDistance / numSteps;

previousConfig = previousConfig';

for s = 1:numSteps
    currentDropPos(3,4) = currentDropPos(3,4) - dz;

    [cfgDrop, ~] = ik(conf.eeName, currentDropPos, weights, previousConfig);

    % Boden Simulieren
    real_Bottom = conf.kiste.pos(3) + conf.bottle.(identifiedType)(1);

    if currentDropPos(3,4) <= real_Bottom;
        contactDetected = true;
        measuredHeight = currentDropPos(3,4) - conf.kiste.pos(3);
        fprintf('Kontakt! Flasche steht auf dem Boden\n');
        break;
    end
    
    show(robot, cfgDrop, 'PreserverPlot', false, 'Frames', 'off');
    drawnow limitrate;
    previousConfig = cfgDrop;
end

currentTform = getTransform(robot, previousConfig(:), conf.eeName);

currentX = currentTform(1,4);
currentY = currentTform(2,4);
currentZ = currentTform(3,4);

% Zürück zur main-Pos
fprintf('Fahre zurück zur Ausgangssituation. \n');

toHomePos = trvec2tform([currentX, currentY, currentZ]) * axang2tform([0 1 0 pi]);

[cfgToHome, ~] = ik(conf.eeName, toHomePos, weights, previousConfig);

[qTrajRRT, success] = planSafePath(robot, env, cfgToHome, cfgHome);
if success
    for i = 1:size(qTrajRRT, 1)
        currentQ = qTrajRRT(i,:);
        
        show(robot, currentQ', 'PreservePlot',false, 'Visuals','on', 'Collisions','off');
        drawnow limitrate;
    end
    previousConfig = qTrajRRT(end, :);
end

% Slot als belegt markieren
conf.targets.occupancy(zoneIdx, currentOccupancy) = 1;

%% Master Schleife schließen
    end
end