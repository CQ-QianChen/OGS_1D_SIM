import os
from ogstools.ogs6py import Project
from collections import deque

import numpy as np
import radioactivedecay as rd
import vtuIO
import vtk


def generate_ogsprj(
        output_dir: str = None,
        project_name: str = None,
        decay: bool = False,
        diffusion: bool = False,
        advection: bool = False,
        sorption: bool = False,
        meshes: dict = None,
        nuclide_props: dict = None,
        nuclide_setup: dict = None,
        material_props: dict = None,
        medium_props: dict = None,
        sim_setup: dict = None,
        pressure_setup: dict = None

):
    """
    Run the forward solver and the results are stored inside the output_dir folder in vtu and pvd format.

    Args:
        output_dir (str, optional): save the results into the output_dir folder. Defaults to None.
        project_name (str, optional): define a project name for OGS run. Defaults to None.
        decay (bool, optional): consider the decay process. Defaults to False.
        diffusion (bool, optional): consider the diffusion process. Defaults to False.
        advection (bool, optional): consider the advection process. Defaults to False.
        sorption (bool, optional): consider  the sorption process. Defaults to False.
        meshes (dict): a dictionary of mesh names.
        nuclide_props (dict): a dictionary of nuclides properties.
        nuclide_setup (dict): a dictionary contains initial and boundary condition for nuclides.
        material_props (dict): a dictionary of rock properties.
        medium_props (dict): a dictionary of medium properties.
        sim_setup (dict): a dictionary contains simulation setup.
        pressure_setup (dict): a dictionary contains values for pressure.

    Returns:
        model : ogs6py executable 'model'.
    """

    prj_name = project_name
    out_dir = output_dir

    model = Project(PROJECT_FILE=f"{prj_name}.prj", output_dir=out_dir)

    mesh_file_path = meshes["file_path"]
    for mesh_k, mesh_v in meshes.items():
        if mesh_k != "file_path" and mesh_k != "dimension":
            model.mesh.add_mesh(filename=os.path.join(mesh_file_path, mesh_v+".vtu"))

    # ---- add processes ---- #
    model.processes.set_process(
        name="hc",
        type="ComponentTransport",
        integration_order="2",
        specific_body_force=" ".join(["0"] * (meshes["dimension"] - 1) + ["-1"]),
        
    )
    model.processes.add_process_variable(
        process_variable="pressure", process_variable_name="pressure"
    )

    nuclides = list(nuclide_props.keys())
    for nuclide in nuclides:
        model.processes.add_process_variable(
        process_variable="concentration", process_variable_name=nuclide
    )
        
    # ---- add numerical_stabilization ---- #
    model.add_block(
                blocktag="numerical_stabilization",
                parent_xpath="./processes/process",
                taglist=["type"],
                textlist=["FluxCorrectedTransport"],
            )

    # ---- add media ---- #
    for medium_id in medium_props.keys():
        # ---- add water phase properties ---- #
        # constant values
        model.media.add_property(
            medium_id=medium_id,
            phase_type="AqueousLiquid",
            name="density",
            type="Constant",
            value="1000.0",
        )
        model.media.add_property(
            medium_id=medium_id,
            phase_type="AqueousLiquid",
            name="viscosity",
            type="Constant",
            value="0.001",
        )
        # ---- add medium properties ---- #
        # constant values
        model.media.add_property(
            medium_id=medium_id,
            name="longitudinal_dispersivity",
            type="Constant",
            value="0",
        )
        model.media.add_property(
            medium_id=medium_id,
            name="transversal_dispersivity",
            type="Constant",
            value="0",
        )
        # parameter values can be changed
        model.media.add_property(
            medium_id=medium_id,
            name="permeability",
            type="Parameter",
            parameter_name=medium_id + "kappa",
        )
        model.media.add_property(
            medium_id=medium_id,
            name="porosity",
            type="Parameter",
            parameter_name=medium_id + "porosity",
        )

    # ---- add components ---- #
        for nuclide in nuclides:
                model.media.add_property(
                medium_id=medium_id,
                phase_type="AqueousLiquid",
                component_name=nuclide,
                name="pore_diffusion",
                type="Parameter",
                parameter_name=medium_id+nuclide+"pore_diffusion",
            )
                model.media.add_property(
                medium_id=medium_id,
                phase_type="AqueousLiquid",
                component_name=nuclide,
                name="retardation_factor",
                type="Parameter",
                parameter_name=medium_id+nuclide+"retardation_factor",
            )
                model.media.add_property(
                medium_id=medium_id,
                phase_type="AqueousLiquid",
                component_name=nuclide,
                name="decay_rate",
                type="Constant",
                value=0.0,
            )
        
    
    # ---- add timeloop ---- #
    sim_setup_timeloop_processes = sim_setup['timeloop']['processes']
    timeloop_nonlinear_solver_name = sim_setup_timeloop_processes['nonlinear_solver_name']
    # the error is defined as difference between results vector obtained from two consecutive iterations.
    # If this difference drops below tolerance,the criteria is fulfilled
    # and solver will proceed to the next time step.
    timeloop_convergence_type = sim_setup_timeloop_processes['convergence_type']
    timeloop_norm_type = sim_setup_timeloop_processes['norm_type']
    # relative tolerances applied to solution vector
    timeloop_relative_tol = sim_setup_timeloop_processes['relative_tol']

    time_discretization = sim_setup_timeloop_processes['time_discretization']
    model.time_loop.add_process(
        process="hc",
        nonlinear_solver_name=timeloop_nonlinear_solver_name,
        convergence_type=timeloop_convergence_type,
        norm_type=timeloop_norm_type,
        reltols=timeloop_relative_tol,
        time_discretization=time_discretization,
    )
    
    sim_setup_timeloop_processes_ts = sim_setup_timeloop_processes['time_stepping']
    time_stepping_type = sim_setup_timeloop_processes_ts['type']

    if time_stepping_type == "FixedTimeStepping":
    
        # initial and end simulation time
        t_initial = sim_setup_timeloop_processes_ts['t_initial']
        t_end = sim_setup_timeloop_processes_ts['t_end']
        # time step for each iteration
        delta_t = sim_setup_timeloop_processes_ts['time_step']
        # number of iteration,
        # it is not required that sum of duration of all time steps matches t_end,
        # a time step at t_end will be added.
        if isinstance(sim_setup_timeloop_processes_ts['repeat'], str):
            num_iter = int(sim_setup_timeloop_processes_ts['repeat'])
        else:
            num_iter = [int(iter) for iter in sim_setup_timeloop_processes_ts['repeat']]
        model.time_loop.set_stepping(
            process="hc",
            type=time_stepping_type,
            t_initial=t_initial,
            t_end=t_end,
            repeat=num_iter,
            delta_t=delta_t,
        )

    # write first output 1 time after 10dt, second output 1 time after 10dt+90dt,...
    sim_setup_timeloop_output = sim_setup['timeloop']['output']
    output_repeat = sim_setup_timeloop_output['repeat']  # output 3 times
    output_each_steps = sim_setup_timeloop_output['each_steps']  # it means 10*dt, 90*dt, 900*dt
    
    model.time_loop.add_output(
        type="VTK",
        prefix=prj_name,
        suffix="_ts_{:timestep}_t_{:time}",
        repeat=output_repeat,
        each_steps=output_each_steps,
        variables=[], # by default, all variables are written
    )
    
    # ---- add chemical system ---- #
    if decay:
        # ---- add chemical system ---- #
        nuclides_half_life = [rd.Nuclide(nuclide).half_life() for nuclide in nuclides]
        nuclides_decay_rates = np.log(2) / np.array(nuclides_half_life)

        number_of_nuclides = len(nuclides)
        stoichiometric_coefficients = ["-1", "1"] + ["0"] * (number_of_nuclides - 2)
        model.add_block(
            blocktag="chemical_system",
            block_attrib={"chemical_solver": "SelfContained"},
            parent_xpath=".",
            taglist=["mesh", "linear_solver", "number_of_components"],
            textlist=[
                meshes["reactive_domain"],
                "general_linear_solver",
                f"{number_of_nuclides}",
            ],
        )
        model.add_element(tag="chemical_reactions", parent_xpath="./chemical_system")
        for i in range(number_of_nuclides):
            # create stoichiometric_coefficients
            sc = deque(stoichiometric_coefficients)
            sc.rotate(i)
            if i == number_of_nuclides - 1:
                sc = ["0"] * i + ["-1"]

            model.add_block(
                blocktag="chemical_reaction",
                parent_xpath="./chemical_system/chemical_reactions",
                taglist=[
                    "stoichiometric_coefficients",
                    "reaction_type",
                    "first_order_rate_constant",
                ],
                textlist=[
                    " ".join(sc),
                    "FirstOrderReaction",
                    f"{nuclides_decay_rates[i]}",
                ],
            )

    # ---- add parameters ---- #
    for medium_id in medium_props.keys():
        # parameters for medium
        medium_kappa = material_props[medium_props[medium_id]['name']]['intrinsic_permeability']
        medium_porosity = material_props[medium_props[medium_id]['name']]['porosity']
        
        model.parameters.add_parameter(
            name=medium_id + "kappa",
            type="Constant",
            values=medium_kappa,
        )
        model.parameters.add_parameter(
            name=medium_id + "porosity",
            type="Constant",
            value=medium_porosity,
        )
        # parameter for nuclide
        for nuclide in nuclides:
            # pore diffusion coefficient
            if diffusion:
                effective_diffusion_coefficients = nuclide_props[nuclide][medium_props[medium_id]['name']][
                    "effective_diffusion_coefficient"
                ]
                # accessible_porosity = nuclide_props[nuclide][medium_props[medium_id]['name']][
                #     "accessible_porosity"
                # ]
                # nuclide_pore_diffusion = effective_diffusion_coefficients/accessible_porosity
                nuclide_pore_diffusion = effective_diffusion_coefficients/medium_porosity
            else:
                nuclide_pore_diffusion = 0.0

            model.parameters.add_parameter(
            name=medium_id+nuclide+"pore_diffusion",
            type="Constant",
            value=nuclide_pore_diffusion)

            # retardation factor
            if sorption:
                sorption_coefficient = nuclide_props[nuclide][medium_props[medium_id]['name']]["sorption_coefficient"]
                retardation_factor = 1 + sorption_coefficient * material_props[medium_props[medium_id]['name']]['density']/medium_porosity
            else:
                retardation_factor = 1.0

            model.parameters.add_parameter(
            name=medium_id+nuclide+"retardation_factor",
            type="Constant",
            value=retardation_factor)
    # add initial and boundary conditions for nuclides
    for nuclide in nuclides:
        model.parameters.add_parameter(
            name='c_init_'+nuclide, type="Function", expression=nuclide_setup[nuclide]["initial_condition"]
        )
        model.parameters.add_parameter(
            name='c_bc_'+nuclide, type="Constant", value=nuclide_setup[nuclide]["boundary_condition"]
        )

    # add pressure gradient
    model.parameters.add_parameter(name="p_init", type="Constant", value=pressure_setup["pressure_initial"])
    model.parameters.add_parameter(name="p_top", type="Constant", value=pressure_setup["pressure_top"])
    if advection:
        model.parameters.add_parameter(name="p_bottom", type="Constant", value=pressure_setup["pressure_bottom"])
    
    # ---- add process variables ---- #
    # add process variables for pressure
    model.process_variables.set_ic(
        process_variable_name="pressure",
        components="1",
        order="1",
        initial_condition="p_init",
    )
    

    if advection:
        model.process_variables.add_bc(
            process_variable_name="pressure",
            mesh=meshes["top"],
            type="Dirichlet",
            parameter="p_top",
        )
        model.process_variables.add_bc(
            process_variable_name="pressure",
            mesh=meshes["bottom"],
            type="Dirichlet",
            parameter="p_bottom",
        )
    # add process variables for nuclides
    for nuclide in nuclides:
        model.process_variables.set_ic(
            process_variable_name=nuclide,
            components="1",
            order="1",
            initial_condition='c_init_'+nuclide,
        )
        model.process_variables.add_bc(
            process_variable_name=nuclide,
            mesh=meshes["top"],
            type="Dirichlet",
            parameter='c_bc_'+nuclide,
        )
    # model.write_input(prjfile_path=f"{prj_name}.prj")
    # ---- add linear and non-linear solvers ---- #
    sim_setup_non_linear_solver = sim_setup["non_linear_solver"]
    model_nonlinsolvers_name = sim_setup_non_linear_solver['name']
    model_nonlinsolvers_type = sim_setup_non_linear_solver['type']
    model_nonlinsolvers_max_iter = sim_setup_non_linear_solver['max_iter']
    model_nonlinsolvers_linear_solver = sim_setup_non_linear_solver['linear_solver']

    model.nonlinear_solvers.add_non_lin_solver(
        name=model_nonlinsolvers_name,
        type=model_nonlinsolvers_type,
        max_iter=model_nonlinsolvers_max_iter,
        linear_solver=model_nonlinsolvers_linear_solver,
    )
    # linsolvers set-up
    sim_setup_linear_solver = sim_setup["linear_solver"]
    linsolver_name = sim_setup_linear_solver['name']
    linsolver_kind = sim_setup_linear_solver['kind']
    linsolver_prefix = sim_setup_linear_solver['prefix']
    linsolver_solver_type = sim_setup_linear_solver['solver_type']
    linsolver_precon_type = sim_setup_linear_solver['precon_type']
    linsolver_max_iteration_step = sim_setup_linear_solver['max_iteration_step']
    linsolver_error_tolerance = sim_setup_linear_solver['error_tolerance']
    number_of_linsovers = len(linsolver_name)
    for i in range(number_of_linsovers):
        model.linear_solvers.add_lin_solver(
            name=linsolver_name[i],
            kind=linsolver_kind[i],
            prefix=linsolver_prefix[i],
            solver_type=linsolver_solver_type[i],
            precon_type=linsolver_precon_type[i],
            max_iteration_step=linsolver_max_iteration_step[i],
            error_tolerance=linsolver_error_tolerance[i],
        )

    model.write_input(prjfile_path=f"{prj_name}.prj")
    return model

def get_points_vals(mesh, field_of_interest):
    """Function to extract points coordinates and output variable values from a vtu file.

    Args:
        mesh (vtu): vtu file that contains simulation results
        field_of_interest (str): output variable name

    Returns:
        coords_vals (dict): dictionary with coordinates as keys and output variable values as values
    """

    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(mesh)
    reader.Update()

    output = reader.GetOutput()

    points = output.GetPoints()
    point_data = output.GetPointData()
    field = point_data.GetArray(field_of_interest)

    coords_vals = {
        tuple(points.GetPoint(pid)): field.GetTuple1(pid)
        for pid in range(output.GetNumberOfPoints())}
    return coords_vals

def read_vtu_concentration(vtu_file_path, pvd_name, field_names):
    """Read the concentration of nuclides from a vtu file.

    Args:
        vtu_file_path (str): path to the vtu file.
        pvd_name (str): pvd file name.
        field_names (list): names of the fields.

    Returns:
        coords (np.ndarray): coordinates of the points.
        timesteps_in_s (np.ndarray): time steps in seconds.
        vals(np.ndarray): values of fields at different time steps and points.
    """
    os.chdir(vtu_file_path)
    results_pvd = vtuIO.PVDIO(pvd_name, dim=3)
    
    timesteps_in_s = results_pvd.timesteps

    vals = {}

    for field in field_names:
        vals[field] = {}
        for i in range(len(timesteps_in_s)):
            coords_vals = get_points_vals(results_pvd.vtufilenames[i], field)
            coords_time_vals = {coords + (timesteps_in_s[i],): val for coords, val in coords_vals.items()}
            vals[field].update(coords_time_vals)

    os.chdir('..')
    return vals


