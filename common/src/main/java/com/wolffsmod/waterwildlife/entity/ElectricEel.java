package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Electric eel, Zitteraal, anguille électrique. A knifefish that stuns its prey and has to breathe air. */
public class ElectricEel extends WildFish
{
    public ElectricEel(EntityType<? extends ElectricEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ELECTRIC_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.electric_eel.";
    }
}
