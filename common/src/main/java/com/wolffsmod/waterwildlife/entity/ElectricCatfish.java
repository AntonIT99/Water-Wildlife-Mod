package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Electric catfish, Zitterwels, poisson-chat électrique. Sausage-shaped catfish that stuns fish with 300 to 400 volts. */
public class ElectricCatfish extends WildFish
{
    public ElectricCatfish(EntityType<? extends ElectricCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ELECTRIC_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.electric_catfish.";
    }
}
