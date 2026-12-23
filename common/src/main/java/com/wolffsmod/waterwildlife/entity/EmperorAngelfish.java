package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Emperor angelfish, Imperator-Kaiserfisch, poisson-ange empereur. Alone or in pairs. */
public class EmperorAngelfish extends WildFish
{
    public EmperorAngelfish(EntityType<? extends EmperorAngelfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EMPEROR_ANGELFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.emperor_angelfish.";
    }
}
