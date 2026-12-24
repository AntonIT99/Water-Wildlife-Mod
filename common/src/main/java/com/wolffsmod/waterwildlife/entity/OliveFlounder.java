package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Olive flounder, Japanische Flunder, cardeau hirame. The hirame of Japan: both eyes left, large teeth. */
public class OliveFlounder extends WildFish
{
    public OliveFlounder(EntityType<? extends OliveFlounder> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OLIVE_FLOUNDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.olive_flounder.";
    }
}
