package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Swims about between glass walls, on its own or at the head of a shoal: calmly from place to place, in curves instead of
 * against the glass, and with pauses. It steers straight for places it can see, so it needs no paths.
 */
public class PaceGoal extends Goal
{
    private static final int PLACES_TO_COMPARE = 8;
    private static final double SLOWEST = 0.8;
    private static final double FASTEST = 1.5;
    private static final double PAUSES = 0.35;
    private static final int SHORTEST_PAUSE = 30;
    private static final int LONGEST_PAUSE = 140;
    /** It gives up after this many times the ticks that the way should take. */
    private static final double PATIENCE = 2.0;
    /** It picks its next goal this many body lengths before it reaches the last one, and so swims a curve. */
    private static final double FORESIGHT = 0.9;
    /** A stretch of this many blocks is as good as a longer one. */
    private static final double LONG_WAY = 3.0;

    private final WildFish fish;
    @Nullable
    private Vec3 target;
    private double speed;
    private int pause;
    private int ticksLeft;

    public PaceGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return this.fish.tank() != null && this.fish.isInWater();
    }

    @Override
    public void start()
    {
        this.target = null;
        this.pause = 0;
    }

    @Override
    public void stop()
    {
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        Tank tank = this.fish.tank();
        if (tank == null || this.pause-- > 0)
            return;
        if (this.target == null)
        {
            setOff(tank);
            return;
        }
        boolean near = this.target.distanceTo(this.fish.position()) < FORESIGHT * this.fish.lengthInBlocks();
        if (!near && this.ticksLeft-- > 0)
        {
            // Bait, food or a hunter may have had its attention in between.
            if (this.fish.getNavigation().isDone())
                this.fish.getMoveControl().setWantedPosition(this.target.x, this.target.y, this.target.z, this.speed);
            return;
        }
        if (this.fish.biology().swimStyle() != SwimStyle.ROVING && this.fish.getRandom().nextDouble() < PAUSES)
        {
            // The last bit of the way it glides.
            this.target = null;
            this.pause = adjustedTickDelay(this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_PAUSE, LONGEST_PAUSE));
            ((FishMoveControl) this.fish.getMoveControl()).stop();
            return;
        }
        setOff(tank);
    }

    private void setOff(Tank tank)
    {
        this.speed = Mth.lerp(this.fish.getRandom().nextDouble(), SLOWEST, FASTEST);
        Vec3 best = null;
        double most = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < PLACES_TO_COMPARE; i++)
        {
            Vec3 place = tank.somewhere(this.fish);
            double worth = worth(place);
            if (worth > most && tank.isClear(this.fish.position(), place))
            {
                best = place;
                most = worth;
            }
        }
        this.target = best == null ? tank.somewhere(this.fish) : best;
        double speedInBlocks = this.speed * this.fish.biology().cruiseSpeed() * this.fish.lengthInBlocks();
        this.ticksLeft = adjustedTickDelay((int) (PATIENCE * 20.0 * this.target.distanceTo(this.fish.position()) / speedInBlocks) + SHORTEST_PAUSE);
        if (best != null)
            return;
        // Everything it can think of lies behind a rock or round a corner.
        this.fish.getNavigation().moveTo(this.target.x, this.target.y, this.target.z, this.speed);
    }

    /** Far away, ahead of it, not much higher or lower, and where its species likes to be. */
    private double worth(Vec3 place)
    {
        Vec3 way = place.subtract(this.fish.position());
        double level = way.horizontalDistance();
        double ahead = level < 1.0E-3 ? 0.0 : (way.x * this.fish.heading().x + way.z * this.fish.heading().z) / level;
        double worth = Math.min(1.0, level / LONG_WAY) + 0.4 * ahead - 0.5 * Math.abs(way.y) / (level + 0.1);
        SwimLevel usual = this.fish.biology().swimLevel();
        if (usual == SwimLevel.NEAR_SURFACE)
            return worth + 0.6 * way.y;
        return usual == SwimLevel.MIDWATER ? worth : worth - 0.6 * way.y;
    }
}
