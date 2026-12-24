package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Beluga, Belugawal, béluga. White whale of the Arctic with a bulging forehead; the young are grey. */
public class BelugaWhale extends WildFish
{
    public BelugaWhale(EntityType<? extends BelugaWhale> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BELUGA_WHALE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.beluga_whale.";
    }
}
