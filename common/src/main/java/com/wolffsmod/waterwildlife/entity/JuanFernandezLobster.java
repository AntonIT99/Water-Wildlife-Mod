package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Juan Fernández Lobster, Juan-Fernández-Languste, Langouste de Juan Fernández. */
public class JuanFernandezLobster extends WildFish
{
    public JuanFernandezLobster(EntityType<? extends JuanFernandezLobster> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JUAN_FERNANDEZ_LOBSTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.juan_fernandez_lobster.";
    }
}
