package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Humpback whale, Buckelwal, baleine à bosse. Giant with flippers a third as long as itself. */
public class HumpbackWhale extends WildFish
{
    public HumpbackWhale(EntityType<? extends HumpbackWhale> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HUMPBACK_WHALE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.humpback_whale.";
    }
}
