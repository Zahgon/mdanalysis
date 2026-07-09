
import logging
import warnings
from collections import defaultdict

import numpy as np

from MDAnalysis import MissingDataWarning, NoDataError, SelectionError
from MDAnalysis.lib.distances import calc_angles, capped_distance
from MDAnalysis.lib.NeighborSearch import AtomNeighborSearch

from ..base import AnalysisBase

logger = logging.getLogger("MDAnalysis.analysis.WaterBridgeAnalysis")


class WaterBridgeAnalysis(AnalysisBase):


    DEFAULT_DONORS = {
        "CHARMM27": tuple(
            {
                "N",
                "OH2",
                "OW",
                "NE",
                "NH1",
                "NH2",
                "ND2",
                "SG",
                "NE2",
                "ND1",
                "NZ",
                "OG",
                "OG1",
                "NE1",
                "OH",
            }
        ),
        "GLYCAM06": tuple({"N", "NT", "N3", "OH", "OW"}),
        "other": tuple(set([])),
    }

    DEFAULT_ACCEPTORS = {
        "CHARMM27": tuple(
            {
                "O",
                "OC1",
                "OC2",
                "OH2",
                "OW",
                "OD1",
                "OD2",
                "SG",
                "OE1",
                "OE1",
                "OE2",
                "ND1",
                "NE2",
                "SD",
                "OG",
                "OG1",
                "OH",
            }
        ),
        "GLYCAM06": tuple(
            {"N", "NT", "O", "O2", "OH", "OS", "OW", "OY", "SM"}
        ),
        "other": tuple(set([])),
    }

    r_cov = defaultdict(
        lambda: 1.5, N=1.31, O=1.31, P=1.58, S=1.55  # default value
    )  # noqa: E741

    def __init__(
        self,
        universe,
        selection1="protein",
        selection2="not resname SOL",
        water_selection="resname SOL",
        order=1,
        selection1_type="both",
        update_selection=False,
        update_water_selection=True,
        filter_first=True,
        distance_type="hydrogen",
        distance=3.0,
        angle=120.0,
        forcefield="CHARMM27",
        donors=None,
        acceptors=None,
        output_format="sele1_sele2",
        debug=None,
        pbc=False,
        **kwargs,
    ):
        """Set up the calculation of water bridges between two selections in a
        universe.

        The timeseries is accessible as the attribute
        :attr:`WaterBridgeAnalysis.results.timeseries`.

        If no hydrogen bonds are detected or if the initial check fails, look
        at the log output (enable with :func:`MDAnalysis.start_logging` and set
        `verbose` ``=True``). It is likely that the default names for donors
        and acceptors are not suitable (especially for non-standard
        ligands). In this case, either change the `forcefield` or use
        customized `donors` and/or `acceptors`.

        Parameters
        ----------
        universe : Universe
            Universe object
        selection1 : str (optional)
            Selection string for first selection ['protein']
        selection2 : str (optional)
            Selection string for second selection ['not resname SOL']
            This string selects everything except water where water is assumed
            to have a residue name as SOL.
        water_selection : str (optional)
            Selection string for bridging water selection ['resname SOL']
            The default selection assumes that the water molecules have residue
            name "SOL". Change it to the appropriate selection for your
            specific force field.

            However, in theory, this selection can be anything which forms
            a hydrogen bond with selection 1 and selection 2.
        order : int (optional)
            The maximum number of water bridges linking both selections.
            if the order is set to 3, then all the residues linked with less
            than three water molecules will be detected. [1]

            Computation of high order water bridges can be very time-consuming.
            Think carefully before running the calculation, do you really want
            to compute the 20th order water bridge between domain A and domain
            B or you just want to know the third order water bridge between two
            residues.
        selection1_type : {"donor", "acceptor", "both"} (optional)
            Selection 1 can be 'donor', 'acceptor' or 'both'. Note that the
            value for `selection1_type` automatically determines how
            `selection2` handles donors and acceptors: If `selection1` contains
            'both' then `selection2` will also contain 'both'. If `selection1`
            is set to 'donor' then `selection2` is 'acceptor' (and vice versa).
            ['both'].
        update_selection : bool (optional)
            Update selection 1 and 2 at each frame. Setting to ``True`` if the
            selection is not static. Selections are filtered first to speed up
            performance. Thus, setting to ``True`` is recommended if contact
            surface between selection 1 and selection 2 is constantly
            changing. [``False``]
        update_water_selection : bool (optional)
            Update selection of water at each frame. Setting to ``False`` is
            **only** recommended when the total amount of water molecules in
            the simulation are small and when water molecules remain static
            across the simulation.

            However, in normal simulations, only a tiny proportion of water is
            engaged in the formation of water bridge. It is recommended to
            update the water selection and set keyword `filter_first` to
            ``True`` so as to filter out water not residing between the two
            selections. [``True``]
        filter_first : bool (optional)
            Filter the water selection to only include water within 4 Å +
            `order` * (2 Å + `distance`) away from `both` selection 1 and
            selection 2.
            Selection 1 and selection 2 are both filtered to only include atoms
            with the same distance away from the other selection. [``True``]
        distance : float (optional)
            Distance cutoff for hydrogen bonds; only interactions with a H-A
            distance <= `distance` (and the appropriate D-H-A angle, see
            `angle`) are recorded. (Note: `distance_type` can change this to
            the D-A distance.) [3.0]
        angle : float (optional)
            Angle cutoff for hydrogen bonds; an ideal H-bond has an angle of
            180º.  A hydrogen bond is only recorded if the D-H-A angle is
            >=  `angle`. The default of 120º also finds fairly non-specific
            hydrogen interactions and possibly better value is 150º. [120.0]
        forcefield : {"CHARMM27", "GLYCAM06", "other"} (optional)
            Name of the forcefield used. Switches between different
            :attr:`~DEFAULT_DONORS` and
            :attr:`~DEFAULT_ACCEPTORS` values.
            ["CHARMM27"]
        donors : sequence (optional)
            Extra H donor atom types (in addition to those in :attr:`~DEFAULT_DONORS`).
            This shall be the name of the heavy atom that is bonded to the hydrogen.
            For example, the oxygen ('O') in the hydroxyl group. Must be a sequence.
        acceptors : sequence (optional)
            Extra H acceptor atom types (in addition to those in
            :attr:`~DEFAULT_ACCEPTORS`), must be a
            sequence.
        distance_type : {"hydrogen", "heavy"} (optional)
            Measure hydrogen bond lengths between donor and acceptor heavy
            atoms ("heavy") or between donor hydrogen and acceptor heavy
            atom ("hydrogen"). If using "heavy" then one should set the
            *distance* cutoff to a higher value such as 3.5 Å. ["hydrogen"]
        output_format: {"sele1_sele2", "donor_acceptor"} (optional)
            Setting the output format for timeseries and table. If set to
            "sele1_sele2", for each hydrogen bond, the one close to selection 1
            will be placed before selection 2. If set to "donor_acceptor", the
            donor will be placed before acceptor. "sele1_sele2"]
        debug : bool (optional)
            If set to ``True`` enables per-frame debug logging. This is
            disabled by default because it generates a very large amount of
            output in the log file. (Note that a logger must have been started
            to see the output, e.g. using :func:`MDAnalysis.start_logging`.)
        verbose : bool (optional)
            Toggle progress output. (Can also be given as keyword argument to
            :meth:`run`.)

        Notes
        -----
        In order to speed up processing, atoms are filtered by a coarse
        distance criterion before a detailed hydrogen bonding analysis is
        performed (`filter_first` = ``True``).

        If selection 1 and selection 2 are very mobile during the simulation
        and the contact surface is constantly changing (i.e. residues are
        moving farther than 4 Å + `order` * (2 Å + `distance`)), you might
        consider setting the `update_selection` keywords to ``True``
        to ensure correctness.

        .. versionchanged 0.20.0
           The :attr:`WaterBridgeAnalysis.timeseries` has been updated
           see :attr:`WaterBridgeAnalysis.timeseries` for detail.
           This class is now based on
           :class:`~MDAnalysis.analysis.base.AnalysisBase`.


        """
        super(WaterBridgeAnalysis, self).__init__(
            universe.trajectory, **kwargs
        )
        self.water_selection = water_selection
        self.update_water_selection = update_water_selection
        self.debug = debug

        self.output_format = output_format

        self.u = universe
        self.selection1 = selection1
        self.selection2 = selection2
        self.selection1_type = selection1_type
        if "selection2_type" in kwargs:
            raise ValueError("`selection2_type` is not a keyword argument.")

        if selection1 == selection2:
            self.selection1_type = "donor"
        self.update_selection = update_selection
        self.filter_first = filter_first
        self.distance = distance
        if distance_type not in {"hydrogen", "heavy"}:
            raise ValueError(
                f"Only 'hydrogen' and 'heavy' are allowed for option `distance_type' ({distance_type})."
            )
        self.distance_type = distance_type
        self.angle = angle
        self.pbc = pbc and all(self.u.dimensions[:3])
        self.order = order

        if donors is None:
            donors = ()
        if acceptors is None:
            acceptors = ()
        self.forcefield = forcefield
        self.donors = tuple(set(self.DEFAULT_DONORS[forcefield]).union(donors))
        self.acceptors = tuple(
            set(self.DEFAULT_ACCEPTORS[forcefield]).union(acceptors)
        )

        if self.selection1_type not in ("both", "donor", "acceptor"):
            raise ValueError(
                "WaterBridgeAnalysis: "
                "Invalid selection type {0!s}".format(self.selection1_type)
            )

        self.results.network = []
        self.results.timeseries = None
        self.timesteps = None  # time for each frame

        self._log_parameters()

    def _log_parameters(self):
        """Log important parameters to the logfile."""
        logger.info(
            "WaterBridgeAnalysis: selection = %r (update: %r)",
            self.selection2,
            self.update_selection,
        )
        logger.info(
            "WaterBridgeAnalysis: water selection = %r (update: %r)",
            self.water_selection,
            self.update_water_selection,
        )
        logger.info(
            "WaterBridgeAnalysis: criterion: donor %s atom and "
            "acceptor atom distance <= %.3f A",
            self.distance_type,
            self.distance,
        )
        logger.info(
            "WaterBridgeAnalysis: criterion: " "angle D-H-A >= %.3f degrees",
            self.angle,
        )
        logger.info(
            "WaterBridgeAnalysis: force field %s to guess donor and \
        acceptor names",
            self.forcefield,
        )





    def _get_bonded_hydrogens(self, atom):
        pass





    def _traverse_water_network(
        self,
        graph,
        current,
        analysis_func=None,
        output=None,
        link_func=None,
        **kwargs,
    ):
        """
        This function recursively traverses the water network
        self.results.network and finds the hydrogen bonds which connect the
        current atom to the next atom. The newly found hydrogen bond will be
        appended to the hydrogen bonds connecting the selection 1 to the
        current atom via link_func. When selection 2 is reached, the full list
        of hydrogen bonds connecting the selection 1 to selection 2 will be
        fed into analysis_func, which will then modify the output in place.

        :param graph: The connection network describes the connection between
        the atoms in the water network.
        :param current: The hydrogen bonds from selection 1 until now.
        :param analysis_func: The analysis function which is called to analysis
        the hydrogen bonds.
        :param output: where the result is stored.
        :param link_func: The new hydrogen bonds will be appended to current.
        :param kwargs: the keywords which are passed into the analysis_func.
        :return:
        """
        if link_func is None:
            link_func = self._full_link

        if graph is None:
            if analysis_func is not None:
                analysis_func(current, output, self.u, **kwargs)
        else:
            if len(current) <= self.order:
                for node in graph:
                    new = link_func(current, node)
                    self._traverse_water_network(
                        graph[node],
                        new,
                        analysis_func,
                        output,
                        link_func,
                        **kwargs,
                    )

    def _expand_index(self, index):
        """
        Expand the index into (resname, resid, name).
        """
        atom = self.u.atoms[index]
        return (atom.resname, atom.resid, atom.name)

    def _expand_timeseries(self, entry, output_format=None):
        """
        Expand the compact data format into the old timeseries form.
        The old is defined as the format for release up to 0.19.2.
        As is discussed in Issue #2177, the internal storage of the hydrogen
        bond information has been changed to the compact format.
        The function takes in the argument `output_format` to see which output
        format will be chosen.
        if `output_format` is not specified, the value will be taken from
        :attr:`output_format`.
        If `output_format` is 'sele1_sele2', the output will be the old water
        bridge analysis format::

          # donor from selection 1 to acceptor in selection 2
          [sele1_index, sele2_index,
           (sele1_resname, sele1_resid, sele1_name),
           (sele2_resname, sele2_resid, sele2_name), dist, angle]

        If `output_format` is 'donor_acceptor', the output will be the old
        hydrogen bond analysis format::

          # From donor to acceptor
          [donor_index, acceptor_index,
           (donor_resname, donor_resid, donor_name),
           (acceptor_resname, acceptor_resid, acceptor_name), dist, angle]
        """
        output_format = output_format or self.output_format
        atom1, heavy_atom1, atom2, heavy_atom2, dist, angle = entry
        if output_format == "sele1_sele2":
            atom1, atom2 = atom1, atom2
        elif output_format == "donor_acceptor":
            if heavy_atom1 is None:
                atom1, atom2 = atom2, atom1
            else:
                atom1, atom2 = atom1, atom2
        else:
            raise KeyError(
                "Only 'sele1_sele2' or 'donor_acceptor' are allowed as output "
                "format"
            )

        return (
            atom1,
            atom2,
            self._expand_index(atom1),
            self._expand_index(atom2),
            dist,
            angle,
        )

    def _generate_timeseries(self, output_format=None):
        r"""Time series of water bridges.

        The output is generated per frame as is explained in
        :ref:`wb_Analysis_Timeseries`. The format of output can be changed via
        the output_format selection. If ``output_format="sele1_sele2"``, the
        hydrogen bond forms a directional link from selection 1 to selection 2.
        If ``output_format="donor_acceptor"``, for each hydrogen bond, the
        donor is always written before the acceptor.

        Note
        ----
        To find an acceptor atom in :attr:`Universe.atoms` by
        *index* one would use ``u.atoms[acceptor_index]``.

        .. versionchanged 0.20.0
           The :attr:`WaterBridgeAnalysis.timeseries` has been updated where
           the donor and acceptor string has been changed to tuple
           (resname string, resid, name_string).


        """
        output_format = output_format or self.output_format


        timeseries = []
        for frame in self.results.network:
            new_frame = []
            self._traverse_water_network(
                frame,
                new_frame,
                analysis_func=analysis,
                output=new_frame,
                link_func=self._compact_link,
            )
            timeseries.append(
                [
                    self._expand_timeseries(entry, output_format)
                    for entry in new_frame
                ]
            )
        return timeseries


    @classmethod
    def _full_link(self, output, node):
        pass

    @classmethod
    def _compact_link(self, output, node):
        pass

    def _count_by_type_analysis(self, current, output, *args, **kwargs):
        pass

    def count_by_type(self, analysis_func=None, **kwargs):
        pass


    def count_by_time(self, analysis_func=None, **kwargs):
        pass


    def timesteps_by_type(self, analysis_func=None, **kwargs):
        pass

    def generate_table(self, output_format=None):
        pass

    def _conclude(self):
        self.results.timeseries = self._generate_timeseries()


    @property
    def timeseries(self):
        wmsg = (
            "The `timeseries` attribute was deprecated in MDAnalysis "
            "2.0.0 and will be removed in MDAnalysis 3.0.0. Please use "
            "`results.timeseries` instead"
        )
        warnings.warn(wmsg, DeprecationWarning)
        return self.results.timeseries
