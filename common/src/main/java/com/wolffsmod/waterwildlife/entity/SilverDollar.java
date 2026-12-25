package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Silver dollar, Silberdollar, dollar d'argent. A piranha's relative that eats plants. */
public class SilverDollar extends WildFish
{
    public SilverDollar(EntityType<? extends SilverDollar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SILVER_DOLLAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.silver_dollar.";
    }
}
