import os
from ogstools.ogs6py.project import Project  # ADDED: direct module path — Project is not exported from __init__.py in ogstools 0.8.0
from collections import deque

import numpy as np
import radioactivedecay as rd
import vtuIO
import vtk
from astropy import constants as const


def generate_ogsprj(
        output_dir,
        project_file_dir,
        project_name,
        decay,
        diffusion,
        advection,
        sorption,
        meshes,
        process_variables,
        medium_ids,
        medium_properties,
        phase_properties,
        nuclide_properties,
        initial_condition,
        boundary_condition,
        sim_setup,
        pressure_setup,
        **kwargs

):
    """
    Run the forward solver and the results are stored inside the output_dir folder in vtu and pvd format.

    Args:
        output_dir (str): save the results into the output_dir folder. 
        project_file_dir (str): save the input project file into the project_file_dir folder. 
        project_name (str): define a project name for OGS run. Defaults to None.
        decay (bool): consider the decay process.
        diffusion (bool): consider the diffusion process. 
        advection (bool): consider the advection process. 
        sorption (bool): consider  the sorption process.
        meshes (dict): a dictionary contains vtu file path with respect to the input project file, dimension of vtu mesh, and names for domain, top, bottom, and reactive_domain vtu meshes.
        process_variables (dict): a dictionary contains process variables.
        medium_ids (dict): a dictionary contains medium_id for each rock unit.
        medium_properties (dict): a dictionary contains medium properties for each rock unit, including longitudinal dispersivity, transversal dispersivity, permeability, porosity, and etc.
        phase_properties (dict): a dictionary contains phase properties for each rock unit, including density, viscosity, and etc.
        nuclide_properties (dict): a dictionary contains pore_diffusion, retardation_factor, and decay_rate for nuclides in different rock units.
        initial_condition (dict): a dictionary contains initial condition for nuclides.
        boundary_condition (dict): a dictionary contains boundary condition for nuclides.
        sim_setup (dict): a dictionary contains simulation setup.
        pressure_setup (dict): a dictionary contains values for pressure setup.
        **kwargs (dict, optional): Additional optional keyword arguments. Supported keys include:
            - secondary_variables (dict): {internal_name: output_name}, or {internal_name_1: output_name_1,..., internal_name_n: output_name_n]}.
            - python_script (dict, optinal): a dictionary contains name of the python script.

    Returns:
        model : ogs6py executable 'model'.
    """

    prj_name = project_name
    out_dir = output_dir
    # ---- create project ---- #
    model = Project(output_file=os.path.join(project_file_dir, f"{prj_name}.prj"), output_dir=out_dir)  # ADDED: use output_file (not PROJECT_FILE kwarg) so prjfile property resolves to the correct path for run_model()

    # ---- add meshes ---- #
    mesh_file_path = meshes["file_path"]
    for mesh_k, mesh_v in meshes.items():
        if mesh_k != "file_path" and mesh_k != "dimension":
            model.mesh.add_mesh(filename=os.path.join(mesh_file_path, mesh_v+".vtu"))

    # ---- add python script ---- #
    if kwargs.get("python_script") is not None:
        model.python_script.set_pyscript(filename=kwargs["python_script"]['filename'])

    # ---- add processes ---- #
    body_force = " ".join(["0"] * (meshes["dimension"]))
    if advection: 
        body_force = " ".join(["0"] * (meshes["dimension"] - 1) + [f"-{const.g0.value}"])
    model.processes.set_process(
        name="hc",
        type="ComponentTransport",
        integration_order="2",
        specific_body_force=body_force 
    )

    for k, v in process_variables.items():
        if isinstance(v, str):
            model.processes.add_process_variable(
                process_variable=k, process_variable_name=v
            )
        else:
            for process_variable_name in v:
                model.processes.add_process_variable(
                    process_variable=k, process_variable_name=process_variable_name
                )
    # ---- add secondary variables ---- #
    if kwargs.get("secondary_variables") is not None:
        for k, v in kwargs["secondary_variables"].items():
                model.processes.add_secondary_variable(
                    internal_name=k, output_name=v
                )


    nuclides =  process_variables["concentration"] 
    # ---- add numerical_stabilization ---- #
    model.add_block(
                blocktag="numerical_stabilization",
                parent_xpath="./processes/process",
                taglist=["type"],
                textlist=["FluxCorrectedTransport"],
            )

    # ---- add media ---- #
    for medium_id in medium_ids.keys():
        # ---- add medium properties ---- #
        for property in medium_properties[medium_ids[medium_id]].keys():
    
            model.media.add_property(
            medium_id=medium_id,
            name=property,
            type=medium_properties[medium_ids[medium_id]][property]['type'],
            value=medium_properties[medium_ids[medium_id]][property]['value'],
            )
        # ---- add phase properties ---- #
        for phase_type in phase_properties[medium_ids[medium_id]].keys():
            for property in phase_properties[medium_ids[medium_id]][phase_type].keys():
                model.media.add_property(
                    medium_id=medium_id,
                    phase_type=phase_type,
                    name=property,
                    type=phase_properties[medium_ids[medium_id]][phase_type][property]['type'],
                    value=phase_properties[medium_ids[medium_id]][phase_type][property]['value'],
                )

        # ---- add components ---- #
        for nuclide in nuclide_properties[medium_ids[medium_id]].keys():
                for property in nuclide_properties[medium_ids[medium_id]][nuclide].keys():
                    property_value = nuclide_properties[medium_ids[medium_id]][nuclide][property]['value']
                    if property == 'pore_diffusion':
                        if not diffusion:
                            property_value = 0.0
                    if property == 'retardation_factor':
                        if not sorption:
                            property_value = 1.0

                    model.media.add_property(
                    medium_id=medium_id,
                    phase_type="AqueousLiquid", # TODO: do we need to add this to solid phase?
                    component_name=nuclide,
                    name=property,
                    type=nuclide_properties[medium_ids[medium_id]][nuclide][property]['type'],
                    value=property_value) 
    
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
    
    # ---- add time stepping ---- #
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
        if isinstance(sim_setup_timeloop_processes_ts['repeat'], list):
            num_iter = [int(iter) for iter in sim_setup_timeloop_processes_ts['repeat']]
        else:
            num_iter = int(sim_setup_timeloop_processes_ts['repeat'])
        model.time_loop.set_stepping(
            process="hc",
            type=time_stepping_type,
            t_initial=t_initial,
            t_end=t_end,
            repeat=num_iter,
            delta_t=delta_t,
        )
    elif time_stepping_type == "IterationNumberBasedTimeStepping":
        # initial and end simulation time
        t_initial = sim_setup_timeloop_processes_ts['t_initial']
        t_end = sim_setup_timeloop_processes_ts['t_end']
        initial_dt = sim_setup_timeloop_processes_ts['initial_dt']
        minimum_dt= sim_setup_timeloop_processes_ts['minimum_dt']
        maximum_dt = sim_setup_timeloop_processes_ts['maximum_dt']
        number_iterations = sim_setup_timeloop_processes_ts['number_iterations']
        multiplier = sim_setup_timeloop_processes_ts['multiplier']
        model.time_loop.set_stepping(
            process="hc",
            type=time_stepping_type,
            t_initial=t_initial,
            initial_dt=initial_dt,
            minimum_dt=minimum_dt,
            maximum_dt=maximum_dt,
            number_iterations = number_iterations,
            multiplier = multiplier
        )
    else:
        raise NotImplementedError(f"Time step '{time_stepping_type}' is not implemented yet.")

    # ---- add output ----#
    
    sim_setup_timeloop_output = sim_setup['timeloop']['output']
    output_repeat = sim_setup_timeloop_output['repeat']  
    output_each_steps = sim_setup_timeloop_output['each_steps']  
    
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
    # add initial conditions for nuclides
    for nuclide in nuclides:
        # add initial condition:
        initial_condition_type = initial_condition[nuclide]['type']
        initial_condition_value = initial_condition[nuclide]['value']
        if initial_condition_type == "Function":
            model.parameters.add_parameter(
                name='c_init_'+nuclide, type=initial_condition_type, expression=initial_condition_value
            )
        elif initial_condition_type == 'Constant':
            model.parameters.add_parameter(
                name='c_init_'+nuclide, type=initial_condition_type, value=initial_condition_value
            )
        else:
            raise NotImplementedError(f"Initial condition type '{initial_condition_type}' is not implemented yet.")
    
    # ---- add process variables ---- #
    # add process variables for pressure
    model.process_variables.set_ic(
        process_variable_name="pressure",
        components="1",
        order="1",
        initial_condition="p_init",
    )
    if advection:
        # add pressure gradient
        model.parameters.add_parameter(name="p_init", type="Constant", value=pressure_setup["pressure_initial"])
        model.parameters.add_parameter(name="p_top", type="Constant", value=pressure_setup["pressure_top"])
        model.parameters.add_parameter(name="p_bottom", type="Constant", value=pressure_setup["pressure_bottom"])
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
    else: 
        model.parameters.add_parameter(name="p_init", type="Constant", value=0.0)
    

    # add process variables for nuclides
    for nuclide in nuclides:
        # set initial conditions
        model.process_variables.set_ic(
            process_variable_name=nuclide,
            components="1",
            order="1",
            initial_condition='c_init_'+nuclide,
        )
        # add boundary conditions
        bc_condition_type = boundary_condition[nuclide]['type']
        bc_condition_value = boundary_condition[nuclide]['value']
        bc_condition_mesh= boundary_condition[nuclide]['mesh']
        if bc_condition_type == 'Dirichlet' or bc_condition_type == 'Neumann':
            if isinstance(bc_condition_value, str):
                model.parameters.add_parameter(
                        name='c_bc_'+nuclide, type="Function", value=bc_condition_value
                        )
            else:
                model.parameters.add_parameter(
                name='c_bc_'+nuclide, type="Constant", value=bc_condition_value
                )
            model.process_variables.add_bc(
                process_variable_name=nuclide,
                mesh=bc_condition_mesh,
                type=bc_condition_type,
                parameter='c_bc_'+nuclide,
            )
        elif bc_condition_type == 'Python':
            model.process_variables.add_bc(
                process_variable_name=nuclide,
                mesh=bc_condition_mesh,
                type=bc_condition_type,
                bc_object=bc_condition_value,
            )
        else:
            raise NotImplementedError(f"Boundary condition type '{bc_condition_type}' is not implemented yet.")

    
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

    model.write_input(prjfile_path=os.path.join(project_file_dir, f"{prj_name}.prj"))
    return model

def get_cell_vals(mesh, field_of_interest):
    """Function to read a specific cell data field and store it alongside its corresponding cell geometry (points that define the cell) in a dictionary.

    Args:
        mesh (vtu): vtu file that contains simulation results.
        field_of_interest (str): name of the cell data array to extract.

    Returns:
        dict: a dict keyed by cell index (int), and each value containing 'point_ids', 'point_coords', and 'value'.
    """
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(mesh)
    reader.Update()

    output = reader.GetOutput()
    n_cells = output.GetNumberOfCells()
    points = output.GetPoints()

    cell_data = output.GetCellData()
    field = cell_data.GetArray(field_of_interest)
    if field is None:
        raise ValueError(
            f"Field '{field_of_interest}' not found in CellData. "
            "Please make sure the field name exists and that it is stored as CellData.")
    
    n_cells = output.GetNumberOfCells()
    n_component = field.GetNumberOfComponents() # dimension of the field of interest

    cell_dict = {}
    for cell_i in range(n_cells):

        cell = output.GetCell(cell_i)
        point_ids = [cell.GetPointId(p) for p in range(cell.GetNumberOfPoints())]
        point_coords = [points.GetPoint(id) for id in point_ids]

        field_values = np.zeros(n_component)
        for comp_j in range(n_component):
            field_values[comp_j] = field.GetComponent(cell_i, comp_j)

        cell_dict[cell_i] = {
            "point_ids": point_ids,
            "points": point_coords,
            "value": field_values
        }
    
    return cell_dict

def get_points_vals(mesh, field_of_interest, get_field_component_index=[2], sort_data=False, sort_by_index=2):
    """Function to extract points coordinates and output variable values from a vtu file.

    Args:
        mesh (vtu): vtu file that contains simulation results.
        field_of_interest (str): name of the point data array to extract.
        get_field_component_index (list, optional): a list that specifies which components of the field to extract for each process variable. The index is the position of the component to extract. Defaults to [2].
        sort_data (bool, optional): whether to sort the data by point coordinates. Defaults to False.
        sort_by_index (int, optional): index of the coordinate to sort by. Defaults to 2 (z-coordinate).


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

    if field is None:
        raise ValueError(
            f"Field '{field_of_interest}' not found in point data. "
            "Please make sure the field name exists and that it is stored as PointData."
        )

    if field.GetNumberOfComponents() > 1:
        coords_vals = {
                        tuple(points.GetPoint(pid)): [field.GetTuple(pid)[i] for i in get_field_component_index] if len(get_field_component_index) > 1 else field.GetTuple(pid)[get_field_component_index[0]]
                        for pid in range(output.GetNumberOfPoints())}
    else:
        coords_vals = {
            tuple(points.GetPoint(pid)): float(field.GetTuple1(pid))
            for pid in range(output.GetNumberOfPoints())}
    
    if sort_data:
        coords_vals_sorted = sorted(coords_vals.items(), key=lambda item: item[0][sort_by_index])
        return dict(coords_vals_sorted)
    
    return coords_vals
   
def read_vtu_concentration(vtu_file_path, pvd_name, field_names, get_field_component_index=[2], sort_data=False, sort_by_index=2):
    """Read the concentration of nuclides from a vtu file.

    Args:
        vtu_file_path (str): path to the vtu file.
        pvd_name (str): pvd file name.
        field_names (list): names of the fields.
        get_field_component_index (list, optional): a list that specifies which components of the field to extract for each process variable. The index is the position of the component to extract. Defaults to [2].
        sort_data (bool, optional): whether to sort the data by point coordinates. Defaults to False.
        sort_by_index (int, optional): index of the coordinate to sort by. Defaults to 2 (z-coordinate).

    Returns:
        vals(np.ndarray): values of fields at different time steps and points.
    """
    original_dir = os.getcwd()
    os.chdir(vtu_file_path)
    results_pvd = vtuIO.PVDIO(pvd_name, dim=3)
    
    timesteps_in_s = results_pvd.timesteps

    vals = {}

    for field in field_names:
        vals[field] = []
        for i in range(len(timesteps_in_s)):
            coords_vals = get_points_vals(results_pvd.vtufilenames[i], field, get_field_component_index=get_field_component_index, sort_data=sort_data, sort_by_index=sort_by_index)
            for coords, val in coords_vals.items():
                vals[field].append({"x": float(coords[0]), "y": float(coords[1]), "z": float(coords[2]), "t": float(timesteps_in_s[i]), "val": val})

    os.chdir(original_dir)
    return vals


