package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ornate wrasse, Meerpfau, girelle paon. */
public class OrnateWrasse extends WildFish
{
    public OrnateWrasse(EntityType<? extends OrnateWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ORNATE_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ornate_wrasse.";
    }
}
