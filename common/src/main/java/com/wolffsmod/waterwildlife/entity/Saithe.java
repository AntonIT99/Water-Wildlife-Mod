package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Saithe or coalfish, Seelachs, lieu noir. The pollack's dark relative, with a straight pale line along its side. */
public class Saithe extends WildFish
{
    public Saithe(EntityType<? extends Saithe> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SAITHE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.saithe.";
    }
}
