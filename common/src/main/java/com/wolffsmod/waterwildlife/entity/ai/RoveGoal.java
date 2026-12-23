package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.ai.util.DefaultRandomPos;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Swims on and on, for a shark that breathes by swimming: in long stretches, mostly ahead, each begun before the last one ends.
 * It steers straight for places it can see, so it needs a path only where it finds no way out. Now and then it passes
 * a diver to have a look, never closer than an arm's length, and then loses interest.
 */
public class RoveGoal extends Goal
{
    private static final int WAYS_COMPARED = 8;
    private static final double SHORTEST_WAY = 8.0;
    private static final double LONGEST_WAY = 22.0;
    /** Degrees by which it usually changes its course, and by how much more with every way it compares. */
    private static final double BEND = 20.0;
    private static final double WIDER_BEND = 20.0;
    /** What a way straight back is worth beside one straight ahead. */
    private static final double TURNING_BACK = 0.4;
    /** Rise or fall for each block of the way. */
    private static final double STEEPEST = 0.25;
    private static final int DEEPEST_LOOK = 16;
    /** Shorter than this a way is no way out. */
    private static final double TOO_SHORT = 1.0;
    /** It picks its next goal this many body lengths before it reaches the last one, and so never stops. */
    private static final double NEAR = 0.8;
    /** It gives up after this many times the ticks that the way should take. */
    private static final double PATIENCE = 2.0;
    private static final double SIGHT = 14.0;
    private static final double CURIOSITY = 0.5;
    /** Between its flank and the diver, in blocks. */
    private static final double RESPECT = 1.8;
    private static final int MOST_PASSES = 3;
    private static final int SHORTEST_BOREDOM = 1200;
    private static final int LONGEST_BOREDOM = 4800;

    private final WildFish fish;
    @Nullable
    private Vec3 target;
    private int ticksLeft;
    private int passes;
    private int boredUntil;

    public RoveGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    /** Between glass walls the {@link PaceGoal} takes over. */
    @Override
    public boolean canUse()
    {
        return this.fish.isInWater() && this.fish.tank() == null;
    }

    @Override
    public void start()
    {
        this.target = null;
    }

    @Override
    public void stop()
    {
        this.target = null;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        // On its way out of a corner.
        if (!this.fish.getNavigation().isDone())
            return;
        if (this.target == null || this.ticksLeft-- <= 0 || this.fish.horizontalCollision || this.target.distanceTo(this.fish.position()) < NEAR * this.fish.lengthInBlocks())
            setOff();
        if (this.target != null)
            this.fish.getMoveControl().setWantedPosition(this.target.x, this.target.y, this.target.z, 1.0);
    }

    private void setOff()
    {
        this.target = besideDiver();
        if (this.target == null)
            this.target = onwards();
        if (this.target == null)
        {
            Vec3 wayOut = DefaultRandomPos.getPos(this.fish, 10, 5);
            if (wayOut != null)
                this.fish.goTo(wayOut, 1.0);
            return;
        }
        double blocksPerTick = this.fish.biology().cruiseSpeed() * this.fish.lengthInBlocks() / 20.0;
        this.ticksLeft = adjustedTickDelay((int) (PATIENCE * this.target.distanceTo(this.fish.position()) / blocksPerTick));
    }

    /** The longest clear way among some, where one ahead counts more than one behind. */
    @Nullable
    private Vec3 onwards()
    {
        RandomSource random = this.fish.getRandom();
        double rise = chooseDepth() - this.fish.getY();
        Vec3 best = null;
        double most = 0.0;
        for (int i = 0; i < WAYS_COMPARED; i++)
        {
            float bend = (float) (random.nextGaussian() * (BEND + i * WIDER_BEND));
            double wanted = Mth.lerp(random.nextDouble(), SHORTEST_WAY, LONGEST_WAY);
            Vec3 way = Vec3.directionFromRotation(0.0F, this.fish.getYRot() + bend).add(0.0, Mth.clamp(rise / wanted, -STEEPEST, STEEPEST), 0.0);
            double clear = clear(way, wanted);
            double worth = clear * Mth.lerp(0.5 + 0.5 * Mth.cos(bend * Mth.DEG_TO_RAD), TURNING_BACK, 1.0);
            if (clear > TOO_SHORT && worth > most)
            {
                best = this.fish.position().add(way.scale(clear));
                most = worth;
            }
        }
        return best;
    }

    /** A height between surface and ground here, where its species likes to be. */
    private double chooseDepth()
    {
        double share = this.fish.getRandom().nextDouble();
        SwimLevel usual = this.fish.biology().swimLevel();
        if (usual != SwimLevel.MIDWATER)
            share = usual == SwimLevel.NEAR_SURFACE ? 1.0 - 0.3 * share : 0.3 * share;
        double height = this.fish.getBbHeight();
        double highest = this.fish.getY() + water(1) - height;
        double lowest = this.fish.getY() - water(-1) + 0.5 * height;
        return highest < lowest ? this.fish.getY() : Mth.lerp(share, lowest, highest);
    }

    /** Blocks of water above it, or below. */
    private int water(int step)
    {
        BlockPos.MutableBlockPos pos = this.fish.blockPosition().mutable();
        int blocks = 0;
        while (blocks < DEEPEST_LOOK && isWater(pos.move(0, step, 0)))
            blocks++;
        return blocks;
    }

    /** How far it could swim this way, at most as far as wanted, with room for its head at the end. */
    private double clear(Vec3 way, double wanted)
    {
        double half = 0.5 * this.fish.lengthInBlocks();
        Vec3 from = this.fish.position().add(0.0, 0.5 * this.fish.getBbHeight(), 0.0);
        Vec3 flank = new Vec3(-way.z, 0.0, way.x).normalize().scale(0.5 * this.fish.getBbWidth());
        double seen = 1.0;
        for (; seen < wanted + half; seen++)
        {
            Vec3 at = from.add(way.scale(seen));
            if (!isWater(BlockPos.containing(at.add(flank))) || !isWater(BlockPos.containing(at.subtract(flank))))
                break;
        }
        return seen - 1.0 - half;
    }

    private boolean isWater(BlockPos pos)
    {
        // Asking about a block in a chunk that is not there would load it.
        return this.fish.level().isLoaded(pos) && this.fish.level().getFluidState(pos).is(FluidTags.WATER);
    }

    /** A place beside a diver whom it wants to look at, or null. */
    @Nullable
    private Vec3 besideDiver()
    {
        if (this.fish.tickCount < this.boredUntil)
            return null;
        RandomSource random = this.fish.getRandom();
        Player diver = this.fish.level().getNearestPlayer(this.fish.getX(), this.fish.getY(), this.fish.getZ(), SIGHT, EntitySelector.NO_SPECTATORS);
        if (diver == null || !diver.isInWater() || random.nextDouble() > CURIOSITY)
            return null;
        Vec3 way = diver.position().subtract(this.fish.position()).multiply(1.0, 0.0, 1.0);
        double distance = way.length();
        double apart = RESPECT + 0.5 * this.fish.getBbWidth();
        if (distance < 2.0 * apart)
            return null;
        Vec3 aside = new Vec3(-way.z, 0.0, way.x).scale((random.nextBoolean() ? apart : -apart) / distance);
        double rise = Mth.clamp(diver.getY() - this.fish.getY(), -STEEPEST * distance, STEEPEST * distance);
        Vec3 there = way.add(aside).add(0.0, rise, 0.0);
        double far = there.length();
        if (clear(there.scale(1.0 / far), far) < far)
            return null;
        if (++this.passes >= MOST_PASSES)
        {
            this.passes = 0;
            this.boredUntil = this.fish.tickCount + random.nextIntBetweenInclusive(SHORTEST_BOREDOM, LONGEST_BOREDOM);
        }
        return this.fish.position().add(there);
    }
}
