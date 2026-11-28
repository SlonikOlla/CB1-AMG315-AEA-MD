#!/usr/bin/env python3
import argparse
import os

from openmm import *
from openmm.app import *
from openmm.unit import *

p = argparse.ArgumentParser()
p.add_argument("--pdb", required=True)
p.add_argument("--system", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--prefix", required=True)
p.add_argument("--final-step", type=int, required=True)
args = p.parse_args()

for path in (args.pdb, args.system, args.checkpoint):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

if args.final_step <= 0:
    raise ValueError("Final step must be positive")

outputs = [
    args.prefix + ext
    for ext in (".dcd", ".log", ".chk", "_state.xml", "_final.pdb")
]

for path in outputs:
    if os.path.exists(path):
        raise RuntimeError("REFUSING OVERWRITE: " + path)

pdb = PDBFile(args.pdb)

with open(args.system) as f:
    system = XmlSerializer.deserialize(f.read())

system.addForce(
    MonteCarloMembraneBarostat(
        1*bar,
        0*bar*nanometer,
        310*kelvin,
        MonteCarloMembraneBarostat.XYIsotropic,
        MonteCarloMembraneBarostat.ZFree,
        25
    )
)

integrator = LangevinMiddleIntegrator(
    310*kelvin,
    1/picosecond,
    0.002*picoseconds
)

simulation = Simulation(
    pdb.topology,
    system,
    integrator,
    Platform.getPlatformByName("OpenCL"),
    {"Precision": "mixed"}
)

simulation.loadCheckpoint(args.checkpoint)

start = simulation.currentStep
remaining = args.final_step - start

print("CHECKPOINT STEP:", start, flush=True)
print("TARGET STEP:", args.final_step, flush=True)
print("REMAINING STEPS:", remaining, flush=True)

if remaining <= 0:
    raise RuntimeError("Checkpoint already reached target")

if start % 5000 != 0:
    raise RuntimeError(
        f"Checkpoint step {start} is not aligned to the "
        "5000-step trajectory reporting interval"
    )

if start % 25000 != 0:
    raise RuntimeError(
        f"Checkpoint step {start} is not aligned to the "
        "25000-step checkpoint reporting interval"
    )

print("CHECKPOINT ALIGNMENT: PASS", flush=True)

simulation.reporters.append(
    DCDReporter(args.prefix + ".dcd", 5000)
)

simulation.reporters.append(
    StateDataReporter(
        args.prefix + ".log",
        5000,
        step=True,
        time=True,
        potentialEnergy=True,
        kineticEnergy=True,
        totalEnergy=True,
        temperature=True,
        volume=True,
        density=True,
        speed=True,
        remainingTime=True,
        totalSteps=remaining,
        separator="\t"
    )
)

simulation.reporters.append(
    CheckpointReporter(args.prefix + ".chk", 25000)
)

simulation.step(remaining)

assert simulation.currentStep == args.final_step

state = simulation.context.getState(
    getPositions=True,
    getVelocities=True,
    getParameters=True,
    enforcePeriodicBox=True
)

with open(args.prefix + "_state.xml", "w") as f:
    f.write(XmlSerializer.serialize(state))

simulation.topology.setPeriodicBoxVectors(
    state.getPeriodicBoxVectors()
)

with open(args.prefix + "_final.pdb", "w") as f:
    PDBFile.writeFile(
        simulation.topology,
        state.getPositions(),
        f,
        keepIds=True
    )

print("RECOVERY COMPLETE", flush=True)
