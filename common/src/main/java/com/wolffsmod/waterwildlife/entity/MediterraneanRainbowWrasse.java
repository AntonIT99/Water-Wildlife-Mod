package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mediterranean rainbow wrasse, Meerjunker, girelle. The large ones are males in colours of their own. */
public class MediterraneanRainbowWrasse extends WildFish
{
    public MediterraneanRainbowWrasse(EntityType<? extends MediterraneanRainbowWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEDITERRANEAN_RAINBOW_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mediterranean_rainbow_wrasse.";
    }
}
