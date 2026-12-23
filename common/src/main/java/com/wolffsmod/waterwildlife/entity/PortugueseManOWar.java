package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Portuguese man o' war, Portugiesische Galeere, galère portugaise. Sails on the surface and trails long tentacles. */
public class PortugueseManOWar extends WildJellyfish
{
    public PortugueseManOWar(EntityType<? extends PortugueseManOWar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PORTUGUESE_MAN_O_WAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.portuguese_man_o_war.";
    }
}
