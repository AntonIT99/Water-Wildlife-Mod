package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue whale, Blauwal, baleine bleue. The largest of all animals, which filters krill and blows higher than any other. */
public class BlueWhale extends WildFish
{
    public BlueWhale(EntityType<? extends BlueWhale> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_WHALE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_whale.";
    }
}
