package com.wolffsmod.waterwildlife.diving;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.phys.Vec3;

import java.util.Map;
import java.util.WeakHashMap;

/** What the server knows about each player in the water: how fast they swim, how deep they are and when they breathe. */
public final class Divers
{
    /** Players are measured once for all animals around them. */
    private static final int INTERVAL = 10;
    /** Farther than this in one tick is no swimming. */
    private static final double TELEPORT = 8.0;
    /** Whoever sneaks comes this much closer. */
    private static final double SNEAKING = 0.45;
    /** How long the bubbles of a breath are around. */
    private static final int BUBBLES = 30;
    private static final double BESIDE_MOUTH = 0.35;
    private static final double BELOW_EYES = 0.2;

    private static final Map<Player, Diver> DIVERS = new WeakHashMap<>();

    private Divers()
    {}

    public static void tick(ServerLevel level)
    {
        for (Player player : level.players())
            of(player).measure(player);
    }

    public static DivingRules rules()
    {
        return new DivingRules(WildlifeConfig.airSupply(), WildlifeConfig.depthInfluence(), WildlifeConfig.shynessInfluence());
    }

    private static Diver of(Player player)
    {
        return DIVERS.computeIfAbsent(player, Diver::new);
    }

    // ---- what animals notice

    /**
     * Who is too close to an animal of open water.
     *
     * @param usual
     *            how close it lets one who swims calmly, in blocks
     */
    @Nullable
    public static Player tooClose(WildAnimal animal, double usual)
    {
        DivingRules rules = rules();
        for (Player player : animal.level().players())
        {
            double distance = player.distanceToSqr(animal);
            // Far away are most of them, and what follows costs more.
            if (distance > Mth.square(4.0 * usual * Math.max(1.0, rules.shynessInfluence())) || !EntitySelector.NO_CREATIVE_OR_SPECTATOR.test(player))
                continue;
            double fright = usual * shyness(player, rules);
            if (distance < Mth.square(fright) || distance < Mth.square(fright * rules.mostShynessWhenFished()) && distance < Mth.square(fright * rules.shynessWhenFished(levelOf(animal))))
                return player;
        }
        return null;
    }

    private static double shyness(Player player, DivingRules rules)
    {
        Diver diver = DIVERS.get(player);
        double shyness = diver == null || !player.isInWater() || player.isPassenger() ? 1.0 : rules.shyness(diver.speed, diver.isExhaling(player));
        // One who sneaks sinks, which is no reason to be any shyer.
        return player.isShiftKeyDown() ? SNEAKING * Math.max(1.0, shyness) : shyness;
    }

    /** How many of its kind are left here: 1 is the usual number. */
    private static double levelOf(WildAnimal animal)
    {
        return WildlifeConfig.populationsEnabled() && animal.level() instanceof ServerLevel level ? WildlifeSpawner.of(level).levelAt(level, animal.blockPosition(), animal.species()) : 1.0;
    }

    // ---- breathing

    /** Called for every tick in which a player could not breathe otherwise. Returns whether the tank on the player's back helps. */
    public static boolean breathe(Player player)
    {
        ItemStack tank = DivingTankItem.wornBy(player);
        if (tank.isEmpty() || DivingTankItem.air(tank) <= 0 || !player.isEyeInFluid(FluidTags.WATER))
            return false;
        if (player.level() instanceof ServerLevel level)
            of(player).breathe(level, player, tank);
        return true;
    }

    private static final class Diver
    {
        private Vec3 last;
        private Vec3 measuredAt;
        private long measured;
        /** In blocks per second. The server knows only where players are, not how fast they swim. */
        private double speed;
        /** Where the head went under. In a cave the ceiling would tell nothing about the depth. */
        private double surface;
        private int breath;
        private long exhaled = -BUBBLES;

        private Diver(Player player)
        {
            arrive(player);
        }

        private void arrive(Player player)
        {
            this.last = player.position();
            this.measuredAt = this.last;
            this.measured = player.level().getGameTime();
            this.speed = 0.0;
            this.surface = surfaceAbove(player);
        }

        private void measure(Player player)
        {
            Vec3 here = player.position();
            if (here.distanceToSqr(this.last) > Mth.square(TELEPORT))
                arrive(player);
            this.last = here;
            if (!player.isEyeInFluid(FluidTags.WATER))
                this.surface = player.getEyeY();
            long elapsed = player.level().getGameTime() - this.measured;
            if (elapsed >= 0 && elapsed < INTERVAL)
                return;
            this.speed = elapsed < 0 ? 0.0 : here.distanceTo(this.measuredAt) * 20.0 / elapsed;
            this.measuredAt = here;
            this.measured += elapsed;
        }

        private static double surfaceAbove(Player player)
        {
            BlockPos.MutableBlockPos pos = BlockPos.containing(player.getEyePosition()).mutable();
            while (player.level().getFluidState(pos).is(FluidTags.WATER))
                pos.move(0, 1, 0);
            return Math.max(player.getEyeY(), pos.getY());
        }

        private boolean isExhaling(Player player)
        {
            long since = player.level().getGameTime() - this.exhaled;
            return since >= 0 && since < BUBBLES;
        }

        private void breathe(ServerLevel level, Player player, ItemStack tank)
        {
            this.breath++;
            if (this.breath < DivingRules.breathInterval(this.speed))
                return;
            DivingTankItem.setAir(tank, DivingTankItem.air(tank) - rules().airForBreath(this.breath, this.speed, this.surface - player.getEyeY()));
            this.breath = 0;
            this.exhaled = level.getGameTime();
            // A regulator lets them out on both sides of the mouth, or they would cover the view.
            Vec3 ahead = Vec3.directionFromRotation(0.0F, player.getYRot());
            for (int side = -1; side <= 1; side += 2)
                level.sendParticles(ParticleTypes.BUBBLE_COLUMN_UP, player.getX() - ahead.z * BESIDE_MOUTH * side, player.getEyeY() - BELOW_EYES, player.getZ() + ahead.x * BESIDE_MOUTH * side, 4,
                    0.06, 0.08, 0.06, 0.02);
            level.playSound(null, player.getX(), player.getEyeY(), player.getZ(), SoundEvents.BUBBLE_COLUMN_BUBBLE_POP, SoundSource.PLAYERS, 0.35F, 0.6F + 0.2F * level.random.nextFloat());
        }
    }
}
