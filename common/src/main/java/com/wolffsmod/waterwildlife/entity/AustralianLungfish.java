package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Australian lungfish, Australischer Lungenfisch, dipneuste australien. Active at night, and has a lung. */
public class AustralianLungfish extends WildFish
{
    public AustralianLungfish(EntityType<? extends AustralianLungfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AUSTRALIAN_LUNGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.australian_lungfish.";
    }
}
