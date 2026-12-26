package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.ecology.EventCalendar;
import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.Occasion;
import com.wolffsmod.waterwildlife.ecology.Occasions;
import com.wolffsmod.waterwildlife.ecology.Plenty;
import com.wolffsmod.waterwildlife.ecology.SettledArea;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.ecology.WaterSurvey;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.WhaleFall;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.tags.BiomeTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.Collection;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Brings the animals of an event to the waters of one level and lets them go again when it is over. They count apart from the
 * {@link com.wolffsmod.waterwildlife.ecology.Stock} of the water, which stays as it is, but take the places of small fish around the player, so
 * that the server has not much more to do. All of it follows from the {@link EventCalendar}; nothing is saved but why an animal came.
 */
final class WaterEvents
{
    /** How often to ask the calendar, in ticks. */
    private static final int LOOK_INTERVAL = 100;
    private static final int PLACES_TRIED = 8;
    /** How far from the place, and how much higher or lower, those on the ground come, in blocks. */
    private static final int NEAR_ON_GROUND = 20;
    private static final int MOST_STEPS = 3;
    /** More of these are on their way or beyond the view, and come for those that were eaten: so many times those around the player. */
    private static final int FOLLOWING = 3;
    /** At least this part of the small fish stays, whatever happens. */
    private static final double LEAST_SMALL_FISH = 0.4;
    /** So many hunters or passers-by are enough for a new group; a ball is not filled up fish by fish. */
    private static final int SMALLEST_PART = 6;
    private static final int SPLASHES = 30;
    private static final double SPLASH_SPREAD = 1.4;
    private static final int SOUND_ODDS = 4;
    /** Beyond this nobody sees or hears a dead whale any more, in blocks. */
    private static final double REACH_OF_WHALE = 128.0;
    private static final double LENGTH_OF_WHALE = 12.0;
    /** One comes hungry to a ball of fish, within this many ticks. */
    private static final int FIRST_WAIT = 200;

    private final Map<Long, Known> known = new HashMap<>();
    private final Map<Long, Boolean> deepSea = new HashMap<>();
    private final Map<Long, Map<WaterEvent, Started>> started = new HashMap<>();
    private final Map<Lost, Integer> lost = new HashMap<>();
    private final Map<Long, WhaleFall> whales = new HashMap<>();

    /** What is known about a region, with what it was worked out from. */
    private record Known(Object communities, Map<WaterEvent, Long> active, boolean bare, long looked, List<Occasion<WildSpecies>> occasions)
    {}

    /** An event that an operator has started. */
    private record Started(long number, long since)
    {}

    private record Lost(WaterEvent event, long number, int x, int z, String species)
    {}

    // ---- what happens where

    private static long key(int x, int z)
    {
        return ChunkPos.asLong(x, z);
    }

    private Map<WaterEvent, Long> active(ServerLevel level, int x, int z)
    {
        EventCalendar calendar = new EventCalendar(level.getSeed(), WildlifeConfig::eventFrequency);
        Map<WaterEvent, Long> active = new EnumMap<>(WaterEvent.class);
        active.putAll(calendar.at(x, z, level.getDayTime(), level.isRaining(), (otherX, otherZ) -> isDeepSea(level, otherX, otherZ)));
        this.started.getOrDefault(key(x, z), Map.of()).forEach((event, one) -> active.put(event, one.number));
        return active;
    }

    /** By the biome that the generator has for it, so that no chunk has to be there. */
    private boolean isDeepSea(ServerLevel level, int x, int z)
    {
        return this.deepSea.computeIfAbsent(key(x, z), key ->
        {
            Holder<Biome> biome = WaterSurveyor.biome(level, x * WaterSurvey.REGION_SIZE + WaterSurvey.REGION_SIZE / 2, z * WaterSurvey.REGION_SIZE + WaterSurvey.REGION_SIZE / 2);
            return biome.is(BiomeTags.IS_DEEP_OCEAN);
        });
    }

    private boolean isWhaleBare(ServerLevel level, int x, int z)
    {
        Started one = this.started.getOrDefault(key(x, z), Map.of()).get(WaterEvent.WHALE_FALL);
        double age = one == null
            ? new EventCalendar(level.getSeed(), WildlifeConfig::eventFrequency).ageOfWhaleFall(x, z, level.getDayTime())
            : (level.getDayTime() - one.since) / (double) EventCalendar.LENGTH_OF_WHALE_FALL;
        return age >= Occasions.BARE_BONES;
    }

    /** The events in a region, each with its animals. */
    List<Occasion<WildSpecies>> in(ServerLevel level, WildlifeSpawner.Region region)
    {
        long key = key(region.x(), region.z());
        long now = level.getGameTime();
        Known here = this.known.get(key);
        boolean isSame = here != null && here.communities == region.communities();
        if (isSame && now >= here.looked && now - here.looked < LOOK_INTERVAL)
            return here.occasions;
        Map<WaterEvent, Long> active = active(level, region.x(), region.z());
        boolean bare = active.containsKey(WaterEvent.WHALE_FALL) && isWhaleBare(level, region.x(), region.z());
        List<Occasion<WildSpecies>> occasions = isSame && here.bare == bare && here.active.equals(active)
            ? here.occasions
            : active.isEmpty() || region.communities().isEmpty()
                ? List.of()
                : Occasions.of(level.getSeed(), region.x(), region.z(), region.survey(), region.body(), WildlifeSpawner.realms(level), species(), active, bare);
        if (this.known.size() >= WaterSurveyor.MAX_REMEMBERED)
            this.known.clear();
        this.known.put(key, new Known(region.communities(), active, bare, now, occasions));
        return occasions;
    }

    /** Whoever wants none of a kind of animals has none at events either. */
    private static Collection<WildSpecies> species()
    {
        return WildlifeEntities.species().stream().filter(species -> WildlifeConfig.maxPerPlayer(species.habitat().guild()) > 0).toList();
    }

    // ---- by command

    /**
     * Lets an event happen in this region until it is stopped or the world is closed.
     *
     * @return null if there are no animals for it
     */
    @Nullable
    Occasion<WildSpecies> start(ServerLevel level, WildlifeSpawner.Region region, WaterEvent event)
    {
        // Those that have no place of their own fill a whole stretch of water. In a single region nothing could come unseen.
        int around = event == WaterEvent.EEL_NIGHT || event == WaterEvent.BLOOM ? 1 : 0;
        // The calendar's own numbers are not negative.
        Started one = new Started(-1L - level.getGameTime(), level.getDayTime());
        for (int x = region.x() - around; x <= region.x() + around; x++)
            for (int z = region.z() - around; z <= region.z() + around; z++)
            {
                this.started.computeIfAbsent(key(x, z), key -> new EnumMap<>(WaterEvent.class)).put(event, one);
                this.known.remove(key(x, z));
            }
        Occasion<WildSpecies> occasion = in(level, region).stream().filter(here -> here.event() == event).findFirst().orElse(null);
        if (occasion == null)
        {
            this.started.values().forEach(events -> events.remove(event, one));
            this.known.clear();
        }
        return occasion;
    }

    /** Ends all events that were started by command, and returns how many. */
    int stop()
    {
        int number = (int) this.started.values().stream().flatMap(events -> events.entrySet().stream()).distinct().count();
        this.started.clear();
        this.known.clear();
        return number;
    }

    // ---- the animals

    /** An animal that came for an event was eaten, caught or killed. */
    void lost(Attendance attendance, WildSpecies species)
    {
        this.lost.merge(new Lost(attendance.event(), attendance.number(), attendance.regionX(), attendance.regionZ(), species.id()), 1, Integer::sum);
    }

    /** Lets those go whose event is over, as soon as nobody sees it. */
    void tidy(ServerLevel level, WildlifeSpawner.Census census)
    {
        Map<Long, Map<WaterEvent, Long>> active = new HashMap<>();
        for (WildAnimal animal : List.copyOf(census.attendants))
        {
            Attendance attendance = animal.attendance();
            if (attendance == null)
                continue;
            if (!attendance.isOver() && !isGoingOn(level, active, attendance.event(), attendance.number(), attendance.regionX(), attendance.regionZ()))
                animal.attend(attendance.over());
            if (animal.attendance().isOver() && WildlifeSpawner.isOutOfSight(level, animal.position(), animal.biology().isHuge()))
            {
                census.attendants.remove(animal);
                animal.discard();
            }
        }
        if (level.getGameTime() % LOOK_INTERVAL < WildlifeSpawner.INTERVAL)
            this.lost.keySet().removeIf(one -> !isGoingOn(level, active, one.event, one.number, one.x, one.z));
        this.whales.values().removeIf(whale ->
        {
            int x = WildlifeSpawner.regionOf(whale.getX());
            int z = WildlifeSpawner.regionOf(whale.getZ());
            // Those who only watch see it too.
            boolean isNear = level.players().stream().anyMatch(player -> player.distanceToSqr(whale) < Mth.square(REACH_OF_WHALE));
            if (!isNear || !isGoingOn(level, active, WaterEvent.WHALE_FALL, whale.number(), x, z) && WildlifeSpawner.isOutOfSight(level, whale.position(), true))
                whale.discard();
            return whale.isRemoved();
        });
    }

    private boolean isGoingOn(ServerLevel level, Map<Long, Map<WaterEvent, Long>> active, WaterEvent event, long number, int x, int z)
    {
        Long now = active.computeIfAbsent(key(x, z), key -> active(level, x, z)).get(event);
        return now != null && now == number;
    }

    /**
     * Adds at most one group of animals.
     *
     * @return whether some came
     */
    boolean settle(ServerLevel level, ServerPlayer player, List<WildlifeSpawner.Region> regions, WildlifeSpawner.Census census, SettledArea area, boolean arriving)
    {
        for (WildlifeSpawner.Region region : regions)
            for (Occasion<WildSpecies> occasion : in(level, region))
                if (settle(level, player, region, occasion, census, area, arriving))
                    return true;
        return false;
    }

    private boolean settle(ServerLevel level, ServerPlayer player, WildlifeSpawner.Region region, Occasion<WildSpecies> occasion, WildlifeSpawner.Census census, SettledArea area, boolean arriving)
    {
        BlockPos place = occasion.place() == null ? null : new BlockPos(occasion.place().x(), occasion.place().y(), occasion.place().z());
        double distance = place == null ? region.distanceTo(player.position()) : Math.sqrt(place.distToCenterSqr(player.getX(), place.getY(), player.getZ()));
        if (distance >= area.farthest())
            return false;
        if (occasion.event() == WaterEvent.WHALE_FALL)
            layWhale(level, region, occasion, place, arriving);

        Attendance attendance = new Attendance(occasion.event(), occasion.number(), region.x(), region.z(), place, false);
        int room = occasion.event().mostAnimals() - census.countAttendants(player, area, occasion.event());
        for (Map.Entry<WildSpecies, Integer> entry : occasion.animals().entrySet())
        {
            WildSpecies species = entry.getKey();
            int amount = entry.getValue();
            int present = census.countAttendants(attendance, species);
            int gone = this.lost.getOrDefault(new Lost(occasion.event(), occasion.number(), region.x(), region.z(), species.id()), 0);
            boolean manyFollow = occasion.event() == WaterEvent.EEL_NIGHT || occasion.event() == WaterEvent.BAIT_BALL && species.habitat().guild() == Guild.SMALL_FISH;
            int left = (manyFollow ? FOLLOWING : 1) * amount - gone - present;
            if (occasion.event() == WaterEvent.BAIT_BALL && species.habitat().guild() == Guild.SMALL_FISH && present > 0)
                splash(level, player, region, place);
            int wanted = Math.min(Math.min(amount - present, left), room);
            if (wanted < Math.max(1, Math.min(SMALLEST_PART, amount / 3)))
                continue;
            for (int i = 0; i < PLACES_TRIED; i++)
            {
                // Those on the ground would not get over every step on their way.
                boolean fromAfar = i % 2 == 1 && !(occasion.event() == WaterEvent.GATHERING && species.habitat().guild() == Guild.BOTTOM_DWELLER);
                Vec3 at = place == null || fromAfar ? inTheRegion(level, player, region, species, occasion.event(), area, arriving) : near(level, place, species, area, arriving);
                if (at == null || !WildlifeSpawner.spawnGroup(level, species, at, wanted, attendance, census))
                    continue;
                makeWay(level, player, census, area, wanted);
                return true;
            }
        }
        return false;
    }

    /** They come from anywhere around, and the place draws them. */
    @Nullable
    private static Vec3 inTheRegion(ServerLevel level, ServerPlayer player, WildlifeSpawner.Region region, WildSpecies species, WaterEvent event, SettledArea area, boolean arriving)
    {
        return WildlifeSpawner.findPlace(level, player, region, species, arriving, area.farthest(),
            kind -> event == WaterEvent.EEL_NIGHT ? kind == WaterKind.RIVER : kind.isSalt() && species.habitat().abundance().containsKey(kind));
    }

    @Nullable
    private static Vec3 near(ServerLevel level, BlockPos place, WildSpecies species, SettledArea area, boolean arriving)
    {
        RandomSource random = level.random;
        boolean onGround = species.habitat().guild() == Guild.BOTTOM_DWELLER;
        int reach = species.habitat().guild() == Guild.SMALL_FISH ? 1 : onGround ? NEAR_ON_GROUND : 6;
        BlockPos.MutableBlockPos pos = place.offset(random.nextIntBetweenInclusive(-reach, reach), onGround ? 4 : random.nextInt(3), random.nextIntBetweenInclusive(-reach, reach)).mutable();
        if (!level.isPositionEntityTicking(pos))
            return null;
        // It may begin in the air above shallow water.
        for (int down = 0; onGround && down < 9 && level.getBlockState(pos.below()).getCollisionShape(level, pos.below()).isEmpty(); down++)
            pos.move(0, -1, 0);
        if (onGround && Math.abs(pos.getY() - place.getY()) > MOST_STEPS)
            return null;
        Vec3 at = Vec3.atBottomCenterOf(pos).add(0.0, onGround ? 0.05 : 0.5, 0.0);
        return level.getFluidState(pos).is(FluidTags.WATER) && WildlifeSpawner.isUnnoticed(level, at, arriving, species.biology(), area.farthest()) ? at : null;
    }

    /** As many small fish leave out of sight as there would be too many now. */
    private static void makeWay(ServerLevel level, ServerPlayer player, WildlifeSpawner.Census census, SettledArea area, int newcomers)
    {
        List<WildAnimal> small = new ArrayList<>(
            census.settled.stream().filter(animal -> animal.species().habitat().guild() == Guild.SMALL_FISH && animal.distanceToSqr(player) < Mth.square(area.reach())).toList());
        int surplus = small.size() - limit(player, census, area, Guild.SMALL_FISH);
        small.removeIf(animal -> !WildlifeSpawner.isOutOfSight(level, animal.position(), false));
        small.stream().limit(Mth.clamp(surplus, 0, newcomers)).forEach(animal ->
        {
            census.remove(animal);
            animal.discard();
        });
    }

    /** How many of a guild there may be around a player besides those that came for an event. */
    static int limit(ServerPlayer player, WildlifeSpawner.Census census, SettledArea area, Guild guild)
    {
        int usual = area.limit(guild, WildlifeConfig.maxPerPlayer(guild));
        if (guild == Guild.SMALL_FISH)
            usual = (int) Math.ceil(usual * plenty(player));
        if (guild != Guild.SMALL_FISH || census.attendants.isEmpty())
            return usual;
        return Math.max((int) (usual * LEAST_SMALL_FISH), usual - census.countAttendants(player, area, null));
    }

    private static double plenty(ServerPlayer player)
    {
        ServerLevel level = player.serverLevel();
        return WildlifeConfig.changingAbundance() ? Plenty.at(level.getSeed(), player.getX(), player.getZ(), level.getDayTime()) : Plenty.USUAL;
    }

    // ---- what one sees and hears

    private void layWhale(ServerLevel level, WildlifeSpawner.Region region, Occasion<WildSpecies> occasion, BlockPos place, boolean arriving)
    {
        boolean bare = isWhaleBare(level, region.x(), region.z());
        long key = key(region.x(), region.z());
        WhaleFall lying = this.whales.get(key);
        if (lying != null && !lying.isRemoved() && lying.number() == occasion.number() && lying.isBare() == bare || !level.isPositionEntityTicking(place))
            return;
        Vec3 at = Vec3.atBottomCenterOf(place);
        if (!arriving && !WildlifeSpawner.isOutOfSight(level, at, true) || arriving && level.players().stream().anyMatch(player -> player.distanceToSqr(at) < Mth.square(LENGTH_OF_WHALE)))
            return;
        if (lying != null)
            lying.discard();
        WhaleFall whale = WildlifeEntities.WHALE_FALL.get().create(level);
        if (whale == null)
            return;
        whale.lie(place, occasion.number(), bare);
        if (level.addFreshEntity(whale))
            this.whales.put(key, whale);
    }

    /** The water boils above a bait ball, which one sees and hears from a boat long before the fish. */
    private static void splash(ServerLevel level, ServerPlayer player, WildlifeSpawner.Region region, BlockPos place)
    {
        WaterSurvey.Column column = region.survey().nearest(place.getX(), place.getY(), place.getZ());
        if (column == null)
            return;
        level.sendParticles(player, ParticleTypes.SPLASH, true, place.getX() + 0.5, column.surface() + 0.05, place.getZ() + 0.5, SPLASHES, SPLASH_SPREAD, 0.02, SPLASH_SPREAD, 0.2);
        if (level.random.nextInt(SOUND_ODDS) == 0)
            level.playSound(null, place.getX() + 0.5, column.surface(), place.getZ() + 0.5, SoundEvents.DOLPHIN_SPLASH, SoundSource.NEUTRAL, 1.6F, 0.8F + 0.6F * level.random.nextFloat());
    }

    /** What an animal that has just come for an event is like. */
    static void prepare(WildAnimal animal, Attendance attendance)
    {
        animal.attend(attendance);
        if (attendance.event() == WaterEvent.BAIT_BALL)
            animal.fill(animal.getRandom().nextInt(FIRST_WAIT));
    }
}
