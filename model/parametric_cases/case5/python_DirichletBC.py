
try:
    import ogs.callbacks as OpenGeoSys
except ModuleNotFoundError:
    import OpenGeoSys

class BCConcentration(OpenGeoSys.BoundaryCondition):
    def getDirichletBCValue(self, _t, coords, _node_id, _primary_vars):
        _x, _y, z = coords

        if z == 0.0:
            return (True, 0.0)

        if z == -150.0 or z == -152.0:
            # continuous release 0.0022 mol/L
            return (True, 0.0022)

        # no Dirichlet BC
        return (False, 0.0)

bc_c = BCConcentration()
