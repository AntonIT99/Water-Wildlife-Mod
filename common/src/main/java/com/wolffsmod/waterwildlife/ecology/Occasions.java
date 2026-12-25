package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.IntSummaryStatistics;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Predicate;

/**
 * Finds out which animals an event brings to a region. It takes those that are native there and suited to its water, whether or not the
 * region has them at other times. An event for which there are none does not happen.
 */
public final class Occasions<S extends Inhabitant>
{
    /** All numbers of animals are estimates, chosen so that there is something to see and the server can bear it. */
    private static final int EELS = 10;
    private static final int LARGE_AT_GATHERING = 12;
    private static final int SMALL_AT_GATHERING = 16;
    private static final double BLOCKS_PER_JELLYFISH = 80.0;
    private static final int MOST_JELLYFISH = 24;
    private static final int BALL = 64;
    private static final int KINDS_OF_HUNTERS = 2;
    private static final int SHOAL_OF_HUNTERS = 5;
    private static final int KINDS_OF_SCAVENGERS = 5;
    private static final int SCAVENGERS = 4;
    /** From this part of its time on, a dead whale is only bones, which feed fewer. The real ones take months to years. */
    public static final double BARE_BONES = 0.4;
    /** So deep the ball has room to escape and hunters to come up from below. */
    private static final int DEPTH_OF_BALL_WATER = 10;
    private static final int BALL_BELOW_SURFACE = 5;
    private static final int ABOVE_GROUND = 2;
    /** Half the length of a whale and a little more, in blocks. */
    private static final int ROOM_FOR_WHALE = 8;
    /** What a fish of the open water weighs that one would notice as a stranger, in kilograms. */
    private static final double LEAST_WANDERER = 5.0;
    /** What the bottom may rise and fall there, in blocks. */
    private static final int MOST_SLOPE = 6;
    /** A gathering takes place over ground of that kind, not at a single stone. In columns. */
    private static final int LEAST_GROUND = 3;

    private final long seed;
    private final int x;
    private final int z;
    private final WaterSurvey survey;
    private final WaterBody body;
    private final Realms realms;
    private final Collection<S> all;

    private Occasions(long seed, int x, int z, WaterSurvey survey, WaterBody body, Realms realms, Collection<S> all)
    {
        this.seed = seed;
        this.x = x;
        this.z = z;
        this.survey = survey;
        this.body = body;
        this.realms = realms;
        this.all = all;
    }

    /**
     * @param active
     *            what happens in the region at present, from the {@link EventCalendar}
     * @param bareWhale
     *            whether only bones are left of a dead whale there
     */
    public static <S extends Inhabitant> List<Occasion<S>> of(long seed, int regionX, int regionZ, WaterSurvey survey, WaterBody body, Realms realms, Collection<S> all, Map<WaterEvent, Long> active,
        boolean bareWhale)
    {
        Occasions<S> here = new Occasions<>(seed, regionX, regionZ, survey, body, realms, all);
        List<Occasion<S>> occasions = new ArrayList<>();
        active.forEach((event, number) ->
        {
            Occasion<S> occasion = switch (event)
            {
                case EEL_NIGHT -> here.eelNight(number);
                case GATHERING -> here.gathering(number);
                case BLOOM -> here.bloom(number);
                case BAIT_BALL -> here.baitBall(number);
                case WHALE_FALL -> here.whaleFall(number, bareWhale);
                case VISITOR -> here.visitor(number);
            };
            if (occasion != null)
                occasions.add(occasion);
        });
        return occasions;
    }

    // ---- the events

    @Nullable
    private Occasion<S> eelNight(long number)
    {
        S eel = first(WaterEvent.EEL_NIGHT, 0L, this.x, this.z, natives(WaterEvent.EEL_NIGHT, WaterKind.RIVER));
        return eel == null ? null : new Occasion<>(WaterEvent.EEL_NIGHT, number, Map.of(eel, EELS), null);
    }

    /** The species and the place depend on the region alone: every time the same ones meet there. */
    @Nullable
    private Occasion<S> gathering(long number)
    {
        List<S> able = natives(WaterEvent.GATHERING, WaterKind.COAST, WaterKind.SEA, WaterKind.DEEP_SEA);
        able.removeIf(species -> grounds(species).size() < LEAST_GROUND);
        S species = first(WaterEvent.GATHERING, 0L, this.x, this.z, able);
        if (species == null)
            return null;
        List<WaterSurvey.Column> grounds = grounds(species);
        boolean staysOnGround = species.habitat().guild() == Guild.BOTTOM_DWELLER;
        // Horseshoe crabs come to the beach, and giant cuttlefish to the rocks right in front of it.
        if (staysOnGround)
            grounds = grounds.stream().sorted(Comparator.comparingInt(WaterSurvey.Column::depth)).limit(LEAST_GROUND).toList();
        WaterSurvey.Column column = chosen(WaterEvent.GATHERING, 0L, grounds);
        int amount = staysOnGround ? SMALL_AT_GATHERING : LARGE_AT_GATHERING;
        return new Occasion<>(WaterEvent.GATHERING, number, Map.of(species, amount), above(column, ABOVE_GROUND));
    }

    private List<WaterSurvey.Column> grounds(S species)
    {
        return this.survey.suitable(species.habitat()).stream().filter(column -> column.kind() != WaterKind.CAVE && species.habitat().likes(column.ground())).toList();
    }

    @Nullable
    private Occasion<S> bloom(long number)
    {
        // The same species in the whole stretch of sea, so not chosen by region.
        S jellyfish = first(WaterEvent.BLOOM, number, 0, 0, natives(WaterEvent.BLOOM, WaterKind.COAST, WaterKind.SEA, WaterKind.DEEP_SEA));
        if (jellyfish == null)
            return null;
        double area = 0.0;
        for (WaterKind kind : WaterKind.values())
            if (kind.isSalt() && kind != WaterKind.ESTUARY)
                area += this.survey.area(kind);
        int amount = (int) Math.min(MOST_JELLYFISH, Math.round(area / BLOCKS_PER_JELLYFISH));
        return amount <= 0 ? null : new Occasion<>(WaterEvent.BLOOM, number, Map.of(jellyfish, amount), null);
    }

    @Nullable
    private Occasion<S> baitBall(long number)
    {
        List<WaterSurvey.Column> deep = this.survey.columns().stream()
            .filter(column -> (column.kind() == WaterKind.SEA || column.kind() == WaterKind.DEEP_SEA) && column.depth() >= DEPTH_OF_BALL_WATER).toList();
        List<S> able = natives(WaterEvent.BAIT_BALL, WaterKind.SEA, WaterKind.DEEP_SEA);
        S prey = first(WaterEvent.BAIT_BALL, number, this.x, this.z, able.stream().filter(species -> species.habitat().guild() == Guild.SMALL_FISH).toList());
        if (prey == null || deep.isEmpty())
            return null;
        Map<S, Integer> animals = new LinkedHashMap<>();
        animals.put(prey, BALL);
        able.stream().filter(species -> species.habitat().guild() != Guild.SMALL_FISH && species.hunts(prey)).sorted(order(WaterEvent.BAIT_BALL, number, this.x, this.z)).limit(KINDS_OF_HUNTERS)
            .forEach(hunter -> animals.put(hunter, Math.min(SHOAL_OF_HUNTERS, hunter.habitat().maxGroup())));
        // Without hunters the shoal would have no reason to pack together.
        if (animals.size() < 2)
            return null;
        WaterSurvey.Column column = chosen(WaterEvent.BAIT_BALL, number, deep);
        return new Occasion<>(WaterEvent.BAIT_BALL, number, animals, new Occasion.Place(column.x(), column.surface() - BALL_BELOW_SURFACE, column.z()));
    }

    @Nullable
    private Occasion<S> whaleFall(long number, boolean bare)
    {
        List<WaterSurvey.Column> deep = this.survey.columns().stream().filter(column -> column.kind() == WaterKind.DEEP_SEA).toList();
        if (deep.isEmpty())
            return null;
        // On the most level ground, or half of the whale would hang in the water.
        WaterSurvey.Column column = deep.stream().min(Comparator.<WaterSurvey.Column>comparingInt(one -> unevenness(one, deep))
            .thenComparingDouble(one -> SeedHash.of(this.seed, WaterEvent.WHALE_FALL.id() + "/column/" + number, one.x(), one.z()))).orElseThrow();
        if (slope(column, deep) > MOST_SLOPE)
            return null;
        Map<S, Integer> animals = new LinkedHashMap<>();
        natives(WaterEvent.WHALE_FALL, WaterKind.DEEP_SEA).stream().filter(species -> !bare || species.habitat().guild() == Guild.BOTTOM_DWELLER)
            .sorted(order(WaterEvent.WHALE_FALL, number, this.x, this.z)).limit(KINDS_OF_SCAVENGERS).forEach(species ->
            {
                int amount = species.habitat().maxGroup() == 1 ? 1 : SCAVENGERS;
                animals.put(species, bare ? Math.max(1, amount / 2) : amount);
            });
        return new Occasion<>(WaterEvent.WHALE_FALL, number, animals, above(column, 0));
    }

    /** By how much the bottom rises and falls below a whale. The edge of the known water counts as very uneven. */
    private static int unevenness(WaterSurvey.Column middle, List<WaterSurvey.Column> deep)
    {
        int all = 2 * ROOM_FOR_WHALE / WaterSurvey.STEP + 1;
        return slope(middle, deep) + all * all - (int) deep.stream().filter(column -> isBelowWhale(column, middle)).count();
    }

    private static int slope(WaterSurvey.Column middle, List<WaterSurvey.Column> deep)
    {
        IntSummaryStatistics bottom = deep.stream().filter(column -> isBelowWhale(column, middle)).mapToInt(column -> column.surface() - column.depth()).summaryStatistics();
        return bottom.getMax() - bottom.getMin();
    }

    private static boolean isBelowWhale(WaterSurvey.Column column, WaterSurvey.Column middle)
    {
        return Math.abs(column.x() - middle.x()) <= ROOM_FOR_WHALE && Math.abs(column.z() - middle.z()) <= ROOM_FOR_WHALE;
    }

    /** One of a kind that lives in the waters next door. In mixed waters there are no strangers. */
    @Nullable
    private Occasion<S> visitor(long number)
    {
        if (this.realms.isMixed())
            return null;
        for (WaterKind kind : List.of(WaterKind.DEEP_SEA, WaterKind.SEA, WaterKind.COAST))
        {
            Set<Realm> home = home(kind);
            S stranger = first(WaterEvent.VISITOR, number, this.x, this.z,
                suited(kind, species -> isWanderer(species) && !species.habitat().isNativeTo(home) && species.habitat().realms().stream().anyMatch(realm -> home.stream().anyMatch(realm::isNear))));
            if (stranger != null)
                return new Occasion<>(WaterEvent.VISITOR, number, Map.of(stranger, 1), null);
        }
        return null;
    }

    /** Those of the open water that swim or drift far. A blenny does not cross an ocean. */
    private static boolean isWanderer(Inhabitant species)
    {
        return switch (species.habitat().guild())
        {
            case LARGE_FISH -> species.kilograms() >= LEAST_WANDERER;
            case GIANT, SHARK, DRIFTER -> true;
            case SMALL_FISH, PREDATOR, BOTTOM_DWELLER -> false;
        };
    }

    // ---- choosing

    private List<S> natives(WaterEvent event, WaterKind... kinds)
    {
        List<S> found = new ArrayList<>();
        for (WaterKind kind : kinds)
        {
            if (this.survey.area(kind) <= 0.0)
                continue;
            Set<Realm> home = home(kind);
            for (S species : suited(kind, species -> species.habitat().events().contains(event) && species.habitat().isNativeTo(home)))
                if (!found.contains(species))
                    found.add(species);
        }
        return found;
    }

    private List<S> suited(WaterKind kind, Predicate<S> wanted)
    {
        if (this.survey.area(kind) <= 0.0)
            return List.of();
        double temperature = this.survey.temperature(kind);
        return this.all.stream().filter(species -> species.habitat().accepts(kind, temperature, this.body.area(kind)) && wanted.test(species)
            && this.survey.suitable(species.habitat()).stream().anyMatch(column -> column.kind() == kind)).toList();
    }

    private Set<Realm> home(WaterKind kind)
    {
        return this.realms.at(this.body.cellX(kind), this.body.cellZ(kind), kind, this.survey.temperature(kind), this.all);
    }

    @Nullable
    private S first(WaterEvent event, long number, int x, int z, List<S> able)
    {
        return able.stream().min(order(event, number, x, z)).orElse(null);
    }

    private Comparator<S> order(WaterEvent event, long number, int x, int z)
    {
        return Comparator.<S>comparingDouble(species -> SeedHash.of(this.seed, event.id() + "/" + species.id() + "/" + number, x, z)).thenComparing(Inhabitant::id);
    }

    private WaterSurvey.Column chosen(WaterEvent event, long number, List<WaterSurvey.Column> columns)
    {
        return columns.get((int) (SeedHash.of(this.seed, event.id() + "/column/" + number, this.x, this.z) * columns.size()));
    }

    private static Occasion.Place above(WaterSurvey.Column column, int blocks)
    {
        return new Occasion.Place(column.x(), column.surface() - column.depth() + Math.min(blocks, column.depth() - 1), column.z());
    }
}
