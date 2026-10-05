from scipy import sparse
import fastplotlib as fpl

from project import SpMVImage

from pathlib import Path
import masknmf

adapter = fpl.enumerate_adapters()[0]
print(adapter.info)
fpl.select_adapter(adapter)

parent_path = Path("/home/kushal/data/alyx/cortexlab/Subjects/")

subject = "SP058"
session = "2024-07-18"

session_path = parent_path.joinpath(subject, session)

dmr_path = session_path.joinpath(f"demix.hdf5")
dmr = masknmf.DemixingResults.from_hdf5(dmr_path)
dmr.to("cuda")

fig = fpl.Figure(
    shape=(1, 2),
    names=["pmd", "ac"],
    controller_ids="sync",
    size=(1200, 700),
    canvas_kwargs={"max_fps": 999, "vsync": False},
)

pmd = fig["pmd"].add_image(dmr.pmd_array[0].cpu().numpy().squeeze(), cmap="viridis")
ac = fig["ac"].add_image(dmr.ac_array[0].cpu().numpy().squeeze(), cmap="viridis")

fig["pmd"].tooltip.enabled = False

t = 0
def update(figure):
    global t
    if t > 10_000:
        t = 0

    pmd.data = dmr.pmd_array[t].cpu().numpy().squeeze()
    ac.data = dmr.ac_array[t].cpu().numpy().squeeze()

    t += 1


fig.add_animations(update)
fig.imgui_show_fps = True
fig.show()
fpl.loop.run()
