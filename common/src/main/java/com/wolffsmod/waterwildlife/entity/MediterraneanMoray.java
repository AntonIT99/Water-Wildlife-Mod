package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mediterranean moray, Mittelmeer-Muräne, murène commune. Hunts at night and spends the day in holes. */
public class MediterraneanMoray extends WildFish
{
    public MediterraneanMoray(EntityType<? extends MediterraneanMoray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEDITERRANEAN_MORAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mediterranean_moray.";
    }
}
