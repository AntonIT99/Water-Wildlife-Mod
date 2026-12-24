package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Beluga sturgeon, Hausen, grand esturgeon. The largest sturgeon: hunts fish in the open sea and climbs rivers to spawn. */
public class BelugaSturgeon extends WildFish
{
    public BelugaSturgeon(EntityType<? extends BelugaSturgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BELUGA_STURGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.beluga_sturgeon.";
    }
}
