package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Spit;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ItemParticleOption;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.tags.BlockTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Shoots insects off plants above the water as an archerfish does: rises to the surface, takes aim, spits a jet of water, and
 * snaps up what falls. The game has no such insects, so there is one wherever leaves hang low enough. Nothing else is ever hit.
 */
public class SpitGoal extends Goal
{
    private static final int LOOK_INTERVAL = 100;
    private static final int PAUSE = 400;
    private static final int PLACES_COMPARED = 16;
    /** It shoots from just below the surface, and only comes up from so far below, in blocks. */
    private static final double DEEPEST = 2.5;
    private static final int LONGEST_RISE = 120;
    /** In multiples of its cruising speed: an insect does not wait for ever. */
    private static final double HASTE = 3.0;
    private static final int AIM = 25;
    private static final float TURN = 14.0F;
    private static final float TILT = -45.0F;
    private static final int FLIGHT = 4;
    private static final int DROPLETS = 6;
    /** How much the jet is bent, as a share of its length. */
    private static final double ARC = 0.08;
    private static final int MOST_SHOTS = 3;
    private static final int LONGEST_FETCH = 60;
    /** Blocks per tick and tick at which crumbs of an item fall. */
    private static final double FALL = 0.04;

    private enum Phase
    {
        RISE, AIM, FLIGHT, FALL, FETCH, DONE
    }

    private final WildFish fish;
    private final Spit spit;
    private Phase phase = Phase.DONE;
    private int phaseTicks;
    private int untilLook;
    private int shots;
    /** Where it shoots from, what it aims at, and where that falls into the water. */
    private Vec3 stand = Vec3.ZERO;
    @Nullable
    private Vec3 target;
    private Vec3 landing = Vec3.ZERO;

    public SpitGoal(WildFish fish, Spit spit)
    {
        this.fish = fish;
        this.spit = spit;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.untilLook-- > 0 || !this.fish.isInWater() || this.fish.threat() != null)
            return false;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL + this.fish.getRandom().nextInt(LOOK_INTERVAL));
        Vec3 surface = AirGoal.surfaceAbove(this.fish.level(), this.fish.position());
        if (surface == null || surface.y - this.fish.getY() > DEEPEST)
            return false;
        this.stand = surface;
        this.target = findTarget();
        return this.target != null;
    }

    /** A spot on a plant that is in sight and within range, with water below it. */
    @Nullable
    private Vec3 findTarget()
    {
        Level level = this.fish.level();
        RandomSource random = this.fish.getRandom();
        double range = this.spit.range();
        for (int i = 0; i < PLACES_COMPARED; i++)
        {
            BlockPos pos = BlockPos.containing(this.stand.add((random.nextDouble() * 2.0 - 1.0) * range, 0.2 + random.nextDouble() * range, (random.nextDouble() * 2.0 - 1.0) * range));
            if (!level.isLoaded(pos) || !carriesInsects(level.getBlockState(pos)))
                continue;
            BlockHitResult seen = level.clip(new ClipContext(this.stand.add(0.0, 0.05, 0.0), Vec3.atCenterOf(pos), ClipContext.Block.OUTLINE, ClipContext.Fluid.NONE, this.fish));
            Vec3 spot = seen.getLocation();
            if (seen.getType() == HitResult.Type.MISS || !seen.getBlockPos().equals(pos) || spot.distanceTo(this.stand) > range || spot.y < this.stand.y + 0.2)
                continue;
            this.landing = new Vec3(spot.x, this.stand.y, spot.z);
            if (OpenWater.isWater(level, BlockPos.containing(this.landing.add(0.0, -0.3, 0.0))))
                return spot;
        }
        return null;
    }

    private static boolean carriesInsects(BlockState state)
    {
        return state.is(BlockTags.LEAVES) || state.is(BlockTags.FLOWERS) || state.is(Blocks.VINE) || state.is(Blocks.MANGROVE_ROOTS) || state.is(Blocks.SUGAR_CANE);
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.phase != Phase.DONE && this.fish.isInWater() && this.fish.threat() == null;
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.shots = 0;
        this.fish.getNavigation().stop();
        enter(Phase.RISE);
    }

    @Override
    public void stop()
    {
        this.phase = Phase.DONE;
        this.target = null;
        this.untilLook = reducedTickDelay(PAUSE + this.fish.getRandom().nextInt(PAUSE));
        this.fish.halt();
    }

    private void enter(Phase next)
    {
        this.phase = next;
        this.phaseTicks = 0;
    }

    @Override
    public void tick()
    {
        if (this.target == null)
            return;
        this.phaseTicks++;
        switch (this.phase)
        {
            case RISE -> rise();
            case AIM -> aim(this.target);
            case FLIGHT -> fly(this.target);
            case FALL -> {
                if (this.phaseTicks >= Math.sqrt(2.0 * (this.target.y - this.landing.y) / FALL))
                    enter(Phase.FETCH);
            }
            case FETCH -> fetch();
            case DONE -> {
            }
        }
    }

    private void rise()
    {
        // Its back stays in the water.
        double height = this.stand.y - this.fish.getBbHeight() - 0.02;
        if (Math.abs(this.fish.getY() - height) < 0.12)
        {
            this.fish.halt();
            enter(Phase.AIM);
        }
        else if (this.phaseTicks > LONGEST_RISE)
            enter(Phase.DONE);
        else
            // Beyond it, for a fish has arrived when it is near.
            this.fish.getMoveControl().setWantedPosition(this.stand.x, height + 0.4 * this.fish.lengthInBlocks() * Math.signum(height - this.fish.getY()), this.stand.z, HASTE);
    }

    private void face(Vec3 place)
    {
        float direction = (float) (Mth.atan2(place.z - this.fish.getZ(), place.x - this.fish.getX()) * Mth.RAD_TO_DEG) - 90.0F;
        this.fish.setYRot(Mth.approachDegrees(this.fish.getYRot(), direction, TURN));
        this.fish.yBodyRot = this.fish.getYRot();
        this.fish.yHeadRot = this.fish.getYRot();
        this.fish.setXRot(TILT);
    }

    private void aim(Vec3 at)
    {
        face(at);
        if (this.phaseTicks < AIM)
            return;
        this.shots++;
        this.fish.countStrike();
        this.fish.playSound(SoundEvents.LLAMA_SPIT, 0.3F, 1.8F);
        enter(Phase.FLIGHT);
    }

    /** The jet runs up to its target in a few ticks and breaks up into falling drops. */
    private void fly(Vec3 at)
    {
        face(at);
        Vec3 from = new Vec3(this.fish.getX(), this.stand.y + 0.05, this.fish.getZ());
        Vec3 way = at.subtract(from);
        if (this.fish.level() instanceof ServerLevel level)
        {
            for (int i = 0; i < DROPLETS; i++)
            {
                double along = (this.phaseTicks - 1 + (double) i / DROPLETS) / FLIGHT;
                Vec3 drop = from.add(way.scale(along)).add(0.0, 4.0 * ARC * way.length() * along * (1.0 - along), 0.0);
                level.sendParticles(ParticleTypes.FALLING_WATER, drop.x, drop.y, drop.z, 1, 0.0, 0.0, 0.0, 0.0);
            }
            if (this.phaseTicks < FLIGHT)
                return;
            level.sendParticles(ParticleTypes.SPLASH, at.x, at.y, at.z, 6, 0.05, 0.05, 0.05, 0.0);
            if (this.fish.getRandom().nextDouble() < this.spit.accuracy(way.length()))
            {
                level.sendParticles(new ItemParticleOption(ParticleTypes.ITEM, new ItemStack(Items.INK_SAC)), at.x, at.y - 0.05, at.z, 2, 0.01, 0.0, 0.01, 0.0);
                enter(Phase.FALL);
                return;
            }
        }
        enter(this.shots < MOST_SHOTS ? Phase.AIM : Phase.DONE);
    }

    private void fetch()
    {
        if (this.fish.mouth().distanceTo(this.landing) < 0.15 + 0.5 * this.fish.lengthInBlocks())
        {
            this.fish.countCatch();
            this.fish.playSound(SoundEvents.GENERIC_EAT, 0.2F, 1.6F);
            if (this.fish.level() instanceof ServerLevel level)
                level.sendParticles(ParticleTypes.SPLASH, this.landing.x, this.landing.y, this.landing.z, 6, 0.1, 0.0, 0.1, 0.0);
            enter(Phase.DONE);
        }
        else if (this.phaseTicks > LONGEST_FETCH)
            enter(Phase.DONE);
        else
            this.fish.getMoveControl().setWantedPosition(this.landing.x, this.landing.y - this.fish.getBbHeight(), this.landing.z, 0.6 * this.fish.burst());
    }
}
