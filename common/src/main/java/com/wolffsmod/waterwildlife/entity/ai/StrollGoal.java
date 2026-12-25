package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.WildWalker;
import org.jetbrains.annotations.Nullable;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/** Walks from place to place on the ground, with long stops in cover. After dark or in the rain a crab of the shore now and then leaves the water for a while. */
public class StrollGoal extends Goal
{
    private static final int SHORTEST_STOP = 100;
    private static final int LONGEST_STOP = 1200;
    /** One in how many walks leads ashore, if it is dark or wet there. */
    private static final int ASHORE_ODDS = 3;
    private static final int SHORTEST_VISIT = 1200;
    private static final int LONGEST_VISIT = 3600;
    private static final double LONGEST_WAY_IN_TANK = 3.0;
    private static final int REACH_ON_LAND = 3;
    private static final int LOOK_FROM_ABOVE = 2;
    private static final int PLACES_TO_COMPARE = 4;
    /** Down in one walk, in blocks. */
    private static final double DEEPEST_STEP = 2.5;
    /** Below the bottom that lies open to the sky, in blocks: a ledge or a wreck, but no cave. */
    private static final int DEEPEST_UNDER_A_ROOF = 4;
    /** For the way and what there is to climb, as a multiple of the time a level way takes, and in ticks. */
    private static final double PATIENCE = 2.0;
    private static final int LEAST_PATIENCE = 100;

    private final WildWalker walker;
    private int untilMove;
    private int untilTired;
    private int visit;

    public StrollGoal(WildWalker walker)
    {
        this.walker = walker;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.untilMove = adjustedTickDelay(this.walker.getRandom().nextInt(LONGEST_STOP));
    }

    @Override
    public void stop()
    {
        this.walker.halt();
    }

    @Override
    public void tick()
    {
        if (this.visit > 0)
            this.visit--;
        if (this.walker.getMoveControl().hasWanted())
        {
            if (this.untilTired-- <= 0)
                this.walker.halt();
            return;
        }
        // A straight way through the water may lead it over a corner of the land.
        if (!this.walker.isInWater() && !isGoodAshore())
            this.untilMove = Math.min(this.untilMove, adjustedTickDelay(SHORTEST_STOP));
        if (this.untilMove-- > 0)
            return;
        this.untilMove = adjustedTickDelay(this.walker.getRandom().nextIntBetweenInclusive(SHORTEST_STOP, LONGEST_STOP));
        Vec3 place = nextPlace();
        if (place == null)
            return;
        double seconds = place.distanceTo(this.walker.position()) / (this.walker.biology().cruiseSpeed() * this.walker.lengthInBlocks());
        this.untilTired = adjustedTickDelay(LEAST_PATIENCE + (int) (PATIENCE * seconds * 20.0));
        this.walker.goTo(place, 1.0);
    }

    @Nullable
    private Vec3 nextPlace()
    {
        if (this.walker.tank() != null)
        {
            // Across a large tank it would be on its way for minutes.
            Vec3 way = Seabed.near(this.walker, 0).subtract(this.walker.position());
            return this.walker.position().add(way.scale(Math.min(1.0, LONGEST_WAY_IN_TANK / way.length())));
        }
        if (!this.walker.isInWater())
        {
            Vec3 water = this.visit <= 0 || !isGoodAshore() ? Shore.waterNear(this.walker) : null;
            return water != null ? water : Shore.besides(this.walker, REACH_ON_LAND);
        }
        // Where somebody keeps it, it has to stay.
        if (this.walker.isWild() && isGoodAshore() && (spawnsAshore() || this.walker.getRandom().nextInt(ASHORE_ODDS) == 0))
        {
            Vec3 land = Shore.landNear(this.walker);
            if (land != null)
            {
                this.visit = adjustedTickDelay(this.walker.getRandom().nextIntBetweenInclusive(SHORTEST_VISIT, LONGEST_VISIT));
                return land;
            }
        }
        return onTheBottom();
    }

    /**
     * Without a limit it would only ever get deeper, down into the caves, since falling is easier than climbing. After dark it keeps to
     * the shallows, where it looks for food.
     */
    @Nullable
    private Vec3 onTheBottom()
    {
        boolean goesUp = this.walker.level().isNight();
        Vec3 best = null;
        for (int i = 0; i < PLACES_TO_COMPARE; i++)
        {
            Vec3 place = !goesUp && i == 0 ? Seabed.shelterNear(this.walker) : Seabed.near(this.walker, LOOK_FROM_ABOVE);
            if (place == null || !isWithinRange(place))
                continue;
            if (!goesUp)
                return place;
            if (best == null || place.y > best.y)
                best = place;
        }
        return best;
    }

    private boolean isWithinRange(Vec3 place)
    {
        if (place.y >= this.walker.getY() - 0.5)
            return true;
        int openBottom = this.walker.level().getHeight(Heightmap.Types.OCEAN_FLOOR, Mth.floor(place.x), Mth.floor(place.z));
        return place.y > this.walker.getY() - DEEPEST_STEP && place.y > openBottom - DEEPEST_UNDER_A_ROOF;
    }

    /** Horseshoe crabs come out of the sea only to lay their eggs. */
    private boolean spawnsAshore()
    {
        Attendance attendance = this.walker.attendance();
        return attendance != null && !attendance.isOver() && attendance.event() == WaterEvent.GATHERING && this.walker.biology().body() == BodyPlan.HORSESHOE_CRAB;
    }

    /** In the sun it would dry out. */
    private boolean isGoodAshore()
    {
        Level level = this.walker.level();
        if (spawnsAshore())
            return level.isNight();
        return this.walker.species().goesAshore() && (level.isNight() || level.isRaining());
    }
}
