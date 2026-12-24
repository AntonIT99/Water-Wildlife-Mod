package com.wolffsmod.waterwildlife.diving;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.platform.SteadyItem;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.sounds.SoundEvents;
import net.minecraft.sounds.SoundSource;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResultHolder;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.UseAnim;
import net.minecraft.world.level.Level;

/** Fills the tank on its user's back for as long as it is worked. */
public class HandPumpItem extends SteadyItem
{
    private static final int STROKE = 10;
    /** For an empty tank, so ten seconds. */
    private static final int STROKES = 20;
    private static final String MESSAGES = "message." + WaterWildlife.MOD_ID + ".hand_pump.";

    public HandPumpItem()
    {
        super(new Properties().stacksTo(1), (stack, lines) -> lines.add(Component.translatable("tooltip." + WaterWildlife.MOD_ID + ".hand_pump").withStyle(ChatFormatting.GRAY)));
    }

    @Override
    public InteractionResultHolder<ItemStack> use(Level level, Player player, InteractionHand hand)
    {
        String obstacle = obstacle(player);
        if (obstacle != null)
        {
            if (!level.isClientSide())
                player.displayClientMessage(Component.translatable(MESSAGES + obstacle), true);
            return InteractionResultHolder.fail(player.getItemInHand(hand));
        }
        player.startUsingItem(hand);
        return InteractionResultHolder.consume(player.getItemInHand(hand));
    }

    /** What keeps this one from pumping, or null. */
    @Nullable
    private static String obstacle(LivingEntity diver)
    {
        ItemStack tank = DivingTankItem.wornBy(diver);
        if (tank.isEmpty())
            return "no_tank";
        if (diver.isEyeInFluid(FluidTags.WATER))
            return "under_water";
        return DivingTankItem.air(tank) >= DivingRules.FULL ? "full" : null;
    }

    @Override
    public void onUseTick(Level level, LivingEntity user, ItemStack stack, int remaining)
    {
        if (level.isClientSide())
            return;
        if (obstacle(user) != null)
        {
            user.stopUsingItem();
            return;
        }
        if (remaining == DURATION || remaining % STROKE != 0)
            return;
        ItemStack tank = DivingTankItem.wornBy(user);
        DivingTankItem.setAir(tank, DivingTankItem.air(tank) + DivingRules.FULL / STROKES);
        // Higher and higher, as the pressure rises.
        float pitch = 0.8F + 0.6F * DivingTankItem.air(tank) / DivingRules.FULL;
        level.playSound(null, user.getX(), user.getY(), user.getZ(), SoundEvents.DISPENSER_FAIL, SoundSource.PLAYERS, 0.4F, pitch);
        if (DivingTankItem.air(tank) >= DivingRules.FULL)
        {
            level.playSound(null, user.getX(), user.getY(), user.getZ(), SoundEvents.FIRE_EXTINGUISH, SoundSource.PLAYERS, 0.2F, 1.8F);
            user.stopUsingItem();
        }
    }

    @Override
    public UseAnim getUseAnimation(ItemStack stack)
    {
        return UseAnim.BRUSH;
    }
}
